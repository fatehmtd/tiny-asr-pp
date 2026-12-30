#include "session.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include "unicode.h"

namespace tinyasrpp {
namespace {
constexpr int64_t CTX = 4 * SR;     // left context of a full pass after a cut inside a sentence
constexpr int64_t PAUSE = 8;        // frames of silence that count as a pause (0.32 s)
constexpr int64_t REFRESH = 5120;   // full passes at least this often while there is new audio (0.32 s)
constexpr size_t ONSET = 5;         // frames of speech to wait for when a sound begins (0.2 s)
constexpr size_t HEARD = 10;        // frames of speech behind words that stay when the next full pass writes nothing (0.4 s)
constexpr double SURE = 1.5;        // seconds a full pass must hear after a sentence end before it is frozen

double system_clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool near(const W &w, const std::vector<W> &l) {
    return std::any_of(l.begin(), l.end(), [&](const W &o) { return std::fabs(o.te - w.te) < 0.5 && norm(o.w) == norm(w.w); });
}

bool starts_with(const std::string &s, const std::string &p) { return s.compare(0, p.size(), p) == 0; }
} // namespace

Session::Session(const Models &m, std::string_view lang, double (*clock)(), size_t beam, bool low_cpu)
    : m_(m), lang_(m.one_lang(lang)), beam_(beam ? beam : DEFAULT_BEAM), clock_(clock ? clock : system_clock), low_cpu_(low_cpu), stream_(m.asr, lang_) {}

std::vector<Event> Session::push(const float *x, size_t n, bool voiced) {
    if (finished_ || n == 0) return {};
    const par::Pass pass(m_.exec.get());
    pending_.insert(pending_.end(), x, x + n);
    const size_t whole = pending_.size() / FR * FR;
    pending_voiced_ = pending_voiced_ || voiced; // of the frame that was begun before
    for (size_t i = 0; i < whole; i += FR) {
        frame(&pending_[i], FR, pending_voiced_);
        pending_voiced_ = voiced;
    }
    pending_.erase(pending_.begin(), pending_.begin() + static_cast<ptrdiff_t>(whole));
    if (pending_.empty()) pending_voiced_ = false;
    return std::exchange(ev_, {});
}

std::vector<Event> Session::finish(bool complete) {
    if (finished_) return {};
    const par::Pass pass(m_.exec.get());
    if (!pending_.empty()) frame(pending_.data(), pending_.size(), pending_voiced_);
    finished_ = true;
    redecode(true);
    if (complete) end_sentence();
    else close_last();
    freeze(open_.size(), pos_, 0);
    heard_.clear();
    display();
    size_t chars = 0;
    for (const auto &ws : committed_) for (const auto &s : sentence_texts(ws)) chars += char_count(s);
    if (committed_.size() >= 2 && chars >= MIN_PARA_CHARS) ev_.push_back({Event::Replace, m_.para->format(committed_, lang().code), {}});
    return std::exchange(ev_, {});
}

// Words for the host, timed after `from` (s).
std::vector<Word> Session::out(const std::vector<W> &ws, double from) const {
    return finish_words(ws, lang(), from, [&](int64_t f) {
        const int64_t i = f - aud0_ / FR;
        return i >= 0 && static_cast<size_t>(i) < flags_.size() ? static_cast<int>(flags_[static_cast<size_t>(i)]) : -1;
    });
}

std::vector<W> Session::stream_tail() const {
    const double o0 = open_from(), after = open_.empty() ? o0 : open_.back().te + 0.04;
    std::vector<W> ws = words(m_.asr.pieces, heard_, 0.0);
    ws.erase(std::remove_if(ws.begin(), ws.end(), [&](const W &w) { return !(w.t >= after && w.t >= o0); }), ws.end());
    return ws;
}

// Keeps only what a full pass can still need: the open region and the left context.
void Session::trim() {
    const int64_t keep = std::max<int64_t>(open0_ - CTX, 0);
    const size_t k = std::min<size_t>(static_cast<size_t>(std::max<int64_t>((keep - aud0_) / FR, 0)), aud_.size() / FR);
    aud_.erase(aud_.begin(), aud_.begin() + static_cast<ptrdiff_t>(k * FR));
    flags_.erase(flags_.begin(), flags_.begin() + static_cast<ptrdiff_t>(std::min(k, flags_.size())));
    aud0_ += static_cast<int64_t>(k) * FR;
    // the stream's tokens before that too, up to the start of a word, so that the words after it stay the same
    size_t j = 0;
    while (j < heard_.size() && static_cast<int64_t>(heard_[j].frame) * FR < keep) j++;
    if (j == heard_.size()) return;
    while (j > 0 && !(heard_[j].id < m_.asr.pieces.size() && starts_with(m_.asr.pieces[heard_[j].id], "\u2581"))) j--;
    heard_.erase(heard_.begin(), heard_.begin() + static_cast<ptrdiff_t>(j));
    decoded_ -= std::min(decoded_, j);
}

// A Partial if the text on screen changes.
void Session::display() {
    // The full pass times a word earlier than the stream, so the stream's copy of its last words (or a piece of one) can
    // come after them: words of the first 0.8 s that repeat the last open (or just frozen) ones go.
    std::vector<W> tw = stream_tail();
    std::vector<std::string> last;
    double last_te = -std::numeric_limits<double>::infinity();
    if (!open_.empty()) {
        last_te = open_.back().te;
        for (size_t i = open_.size() - std::min<size_t>(open_.size(), 3); i < open_.size(); i++) last.push_back(norm(open_[i].w));
    } else if (!last_frozen_.empty()) {
        last_te = last_frozen_.back().first;
        for (const auto &w : last_frozen_) last.push_back(w.second);
    }
    size_t k = 0;
    for (size_t j = 0; k < tw.size() && tw[k].t < last_te + 0.8; k++) {
        const std::string nt = norm(tw[k].w);
        while (j < last.size() && last[j] != nt && (last[j].empty() || char_count(nt) < 2 || !(starts_with(last[j], nt) || starts_with(nt, last[j])))) j++;
        if (j++ >= last.size()) break;
    }
    tw.erase(tw.begin(), tw.begin() + static_cast<ptrdiff_t>(k));

    std::vector<W> ow = open_;
    if (ended_ && !ow.empty()) ow[0].w = cap(ow[0].w);
    Event e{Event::Partial, out(ow, last_end_), {}};
    e.tail = out(tw, e.words.empty() ? last_end_ : static_cast<double>(e.words.back().end));
    if (open_.empty() && ended_) { // the first word with a letter gets the capital
        for (Word &w : e.tail) if (!norm(w.text).empty()) { w.text = cap(w.text); break; }
    }
    // a pause after which the speaker goes on: shown as "...", never committed
    auto &shown_last = e.tail.empty() ? e.words : e.tail;
    if (unfinished_ && !shown_last.empty() && open_end(shown_last.back().text, lang())) shown_last.back().text = close(shown_last.back().text, false, lang());

    std::string key;
    for (const Word &w : e.words) key += w.text + ' ';
    key += '\0';
    for (const Word &w : e.tail) key += w.text + ' ';
    if (key == shown_) return;
    shown_ = std::move(key);
    ev_.push_back(std::move(e));
}

void Session::redecode(bool last) {
    const int64_t a = std::max(aud0_, open0_ - ctx_) / FR, b = pos_ / FR;
    if (b * FR - open0_ < SR / 5) return;
    const auto i = static_cast<size_t>(a - aud0_ / FR), n = std::min<size_t>(static_cast<size_t>(b - aud0_ / FR), aud_.size() / FR) - i;
    // at the end of a sentence the newest frame has no flag yet: silence
    std::vector<uint8_t> v(n);
    for (size_t f = 0; f < n && i + f < flags_.size(); f++) v[f] = flags_[i + f];
    const Compressed c = compress(&aud_[i * FR], v.data(), n, a);
    dec_len_ = static_cast<int64_t>(c.map.size()) * FR;
    if (c.map.empty()) return;
    const double t0 = clock_();
    std::vector<Token> tk;
    if (const auto e = m_.asr.encode_audio(c.x, lang_)) {
        const par::Pass alone(nullptr); // the search has small steps: the other threads sleep instead of spinning between them
        tk = m_.asr.search(*e, lang_, low_cpu_ && !last ? 1 : beam_, bias_ ? &*bias_ : nullptr);
    }
    const double secs = clock_() - t0;
    if (!skip_stream_ && c.x.size() >= static_cast<size_t>(SR) && secs / (static_cast<double>(c.x.size()) / static_cast<double>(SR)) > 0.45) {
        skip_stream_ = true;
        heard_.clear();
    }
    gap_ = (skip_stream_ ? 1.5 : low_cpu_ ? 3.0 : 2.0) * secs * static_cast<double>(SR);
    for (Token &t : tk) t.frame = static_cast<uint32_t>(c.map[std::min<size_t>(t.frame, c.map.size() - 1)]);

    std::vector<W> now = words(m_.asr.pieces, tk, 0.0);
    const double o0 = open_from() - 0.02; // the left context's own words are dropped
    now.erase(std::remove_if(now.begin(), now.end(), [&](const W &w) { return !(w.t >= o0); }), now.end());
    const std::vector<W> prev = std::exchange(open_, {});
    // A full pass never takes away words that two in a row wrote: if it wrote fewer than the last one, those before its
    // first word stay. A word only one of them wrote goes: over the first moments of a sound the model often guesses
    // words nobody said. If it writes nothing at all (it goes blank on some short sentences), they stay when they came
    // from enough speech.
    const bool wrote = !now.empty();
    if (now.size() < prev.size()) {
        const double t1 = wrote ? now[0].t - 0.1 : std::numeric_limits<double>::infinity();
        for (const W &w : prev) if (w.te < t1 && (near(w, sure_) || (!wrote && open_speech_ >= HEARD))) open_.push_back(w);
    }
    open_.insert(open_.end(), now.begin(), now.end());
    if (wrote) open_speech_ = static_cast<size_t>(std::count(v.begin(), v.end(), uint8_t{1}));
    sure_.clear();
    prev_ends_ = std::exchange(ends_, {});
    for (const W &w : open_) {
        if (near(w, prev)) sure_.push_back(w);
        if (is_end(w.w, lang())) ends_.emplace_back(w.te, norm(w.w));
    }
    full_at_ = b * FR;
    dirty_ = false;
    decoded_ = heard_.size();
    commit();
}

// The first n open words are final; the open region starts again at sample `cut`, with `ctx` samples of left context.
void Session::freeze(size_t n, int64_t cut, int64_t ctx) {
    if (n == 0) return;
    const auto end = open_.begin() + static_cast<ptrdiff_t>(n);
    std::vector<W> ws(open_.begin(), end);
    if (ended_) ws[0].w = cap(ws[0].w);
    ended_ = is_end(open_[n - 1].w, lang());
    last_frozen_.clear();
    for (size_t i = n - std::min<size_t>(n, 3); i < n; i++) last_frozen_.emplace_back(open_[i].te, norm(open_[i].w));
    Event e{Event::Commit, out(balance_quotes(std::move(ws)), last_end_), {}};
    if (!e.words.empty()) last_end_ = static_cast<double>(e.words.back().end);
    if (m_.para) committed_.push_back(e.words);
    ev_.push_back(std::move(e));
    open_.erase(open_.begin(), end);
    open0_ = std::llround(static_cast<double>(cut) / static_cast<double>(FR)) * FR;
    ctx_ = ctx;
    trim();
}

// Freezes what the last full pass has settled.
void Session::commit() {
    const auto at = [&](size_t j) { return std::llround((open_[j].te + open_[j + 1].t) / 2.0 * static_cast<double>(SR)); };
    // a sentence end that the next sentence has followed, once enough was heard after it and the pass before wrote it
    // there too: one over a short stretch can end a sentence at a pause that more audio shows to go on
    for (size_t j = open_.size(); j-- > 0;) {
        if (j + 1 == open_.size() || !is_end(open_[j].w, lang())) continue;
        const std::string w = norm(open_[j].w);
        const double te = open_[j].te;
        if (static_cast<double>(full_at_) / static_cast<double>(SR) - te >= SURE &&
            std::any_of(prev_ends_.begin(), prev_ends_.end(), [&](const auto &p) { return std::fabs(p.first - te) < 0.12 && p.second == w; }))
            freeze(j + 1, at(j), SR);
        return;
    }
    if (dec_len_ > CAP)
        if (const auto j = longest_pause(open_)) freeze(*j + 1, at(*j), CTX);
}

// The sentence is over: the open text is final, with the stream's words the full pass did not give, and a full stop if
// the model wrote none.
void Session::end_sentence() {
    const double lim = static_cast<double>(pos_ - quiet_ * FR) / static_cast<double>(SR) + 0.5; // the pause began 0.5 s before
    if (dirty_ || full_at_ < pos_ - FR) redecode(true);
    for (W &w : stream_tail()) if (w.t < lim) open_.push_back(std::move(w));
    spoke_ = unfinished_ = false;
    turn0_ = pos_;
    if (open_.empty()) {
        // nothing said (a noise taken for speech): done with this audio, or the model writes words on it next time
        open0_ = pos_ - FR;
        ctx_ = 0;
        trim();
        return;
    }
    if (!is_end(open_.back().w, lang())) open_.back().w = with_full_stop(open_.back().w, lang());
    freeze(open_.size(), pos_ - FR, 0);
}

// P(the speaker has finished) after the turn so far and `silence` more frames.
std::optional<float> Session::ask_head(int64_t silence) {
    const int64_t from = std::max({aud0_, turn0_, pos_ - (low_cpu_ ? 10 : 30) * SR}) - aud0_;
    Vec turn(aud_.begin() + std::min<ptrdiff_t>(static_cast<ptrdiff_t>(from), static_cast<ptrdiff_t>(aud_.size())), aud_.end());
    turn.resize(turn.size() + static_cast<size_t>(silence * FR));
    const auto p = m_.eou(turn, lang_);
    if (p) {
        Event e{Event::Eou, {}, {}};
        e.at = static_cast<float>(pos_) / static_cast<float>(SR);
        e.p = *p;
        ev_.push_back(std::move(e));
    }
    return p;
}

// The audio stops inside a sentence that ends with no mark or a plain full stop: the head, hearing at least 0.24 s of
// silence after it, gives a full stop or "..." (the model writes a full stop on speech that was cut off too).
void Session::close_last() {
    if (open_.empty() || !open_end(open_.back().w, lang())) return;
    if (const auto p = ask_head(PAD - std::min(quiet_, PAD))) open_.back().w = close(open_.back().w, *p > 0.5f, lang());
}

// One 40 ms frame; the last one of the audio may be shorter.
void Session::frame(const float *x, size_t n, bool voiced) {
    aud_.insert(aud_.end(), x, x + n);
    aud_.resize(aud_.size() + FR - n);
    pos_ += FR;
    if (!skip_stream_) {
        const double t0 = clock_();
        const auto tk = stream_.accept(x, n);
        heard_.insert(heard_.end(), tk.begin(), tk.end());
        stream_secs_ += clock_() - t0;
        stream_aud_ += FR;
        // too slow to run both passes: only the full one
        if (stream_aud_ >= SR && stream_secs_ / (static_cast<double>(stream_aud_) / static_cast<double>(SR)) > 0.55) {
            skip_stream_ = true;
            heard_.clear();
        }
    }
    // The end of the turn: the head at 0.24 s of silence (it was trained on 0 to 0.5 s after the speech). On a yes the
    // sentence is frozen at 0.48 s, so that the full pass hears the word's end, unless speech comes back; a no is asked
    // again then. After 3 s of silence it ends anyway (without the head: 1.6 s). low_cpu: asked once, at 0.48 s.
    if (voiced) {
        spoke_ = true;
        over_ = unfinished_ = false;
        quiet_ = 0;
    } else {
        quiet_++;
        const bool head = m_.asr.has_head();
        if (!spoke_) {
        } else if (head && !low_cpu_ && quiet_ == PAD) {
            if (const auto p = ask_head(0)) (*p > 0.5f ? over_ : unfinished_) = true;
        } else if (head && quiet_ == 2 * PAD) {
            bool end = over_;
            over_ = false;
            if (!end) {
                const double t0 = clock_();
                if (const auto p = ask_head(0)) {
                    if (low_cpu_) gap_ += 3.0 * (clock_() - t0) * static_cast<double>(SR);
                    end = *p > 0.5f;
                    unfinished_ = !end;
                }
            }
            if (end) end_sentence();
        } else if (quiet_ == (head ? 75 : 40)) {
            end_sentence();
        }
    }
    flags_.push_back(voiced);
    // new to decode: speech, or something the stream heard without it
    if (voiced || heard_.size() > decoded_) dirty_ = true;
    // not on the first moments of a sound: the model guesses whole words from 40 ms of it
    const bool onset = voiced && std::any_of(flags_.end() - static_cast<ptrdiff_t>(std::min(ONSET, flags_.size())), flags_.end(), [](uint8_t f) { return !f; });
    const int64_t since = pos_ - full_at_;
    if (dirty_ && !onset && static_cast<double>(since) >= gap_ && (quiet_ >= PAUSE || since >= (low_cpu_ ? 2 : 1) * REFRESH)) redecode(false);
    display();
}

} // namespace tinyasrpp
