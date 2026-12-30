#include "file.h"
#include <algorithm>

namespace tinyasrpp {
namespace {
constexpr size_t LONG = 75;                  // frames of silence that end a sentence
constexpr size_t MAX_CTX = 4 * SR / FR;      // left context a piece may ask for (4 s)
constexpr size_t LOOKAHEAD = SR / FR;        // 1 s of flags after a piece, for its words' times
constexpr size_t TURN = 750;                 // frames the end-of-turn head hears at most (30 s)

double seconds(size_t frame) { return static_cast<double>(static_cast<int64_t>(frame) * FR) / static_cast<double>(SR); }

// Halfway between words j and j + 1
size_t cut(const std::vector<W> &ws, size_t j) { return static_cast<size_t>((ws[j].te + ws[j + 1].t) / 2.0 / 0.04 + 0.5); }
} // namespace

void Transcription::push(const float *pcm, size_t n, bool voiced) {
    if (eof_ || n == 0) return;
    const size_t first = samples_ / FR;
    audio_.insert(audio_.end(), pcm, pcm + n);
    samples_ += n;
    flags_.resize((samples_ + FR - 1) / FR - base_);
    if (voiced) std::fill(flags_.begin() + static_cast<ptrdiff_t>(first - base_), flags_.end(), uint8_t{1});
}

void Transcription::finish(bool complete) {
    if (eof_) return;
    eof_ = true;
    complete_ = complete;
    audio_.resize(flags_.size() * FR);
}

std::optional<size_t> Transcription::speech_from(size_t from) {
    for (size_t i = from, n = frames(); i < n;) {
        hear(i + 250); // 10 s at a time
        for (size_t f = i; f < heard_; f++) if (voiced(f)) return f;
        i = heard_;
    }
    return std::nullopt;
}

// The next piece starts here; what is older than its left context goes.
void Transcription::open_at(size_t frame, size_t ctx) {
    open_ = frame;
    ctx_ = ctx;
    asked_to_ = 0;
    const size_t back = std::max(ctx, MAX_CTX), keep = std::min(open_ > back ? open_ - back : 0, heard_);
    if (keep <= base_) return;
    audio_.erase(audio_.begin(), audio_.begin() + static_cast<ptrdiff_t>((keep - base_) * FR));
    flags_.erase(flags_.begin(), flags_.begin() + static_cast<ptrdiff_t>(keep - base_));
    base_ = keep;
}

std::optional<std::vector<Word>> Transcription::next() {
    const par::Pass pass(m_.exec.get());
    if (!m_.para) return next_piece();
    // false: more audio is needed for n pieces
    const auto fill = [&](size_t n) {
        while (!drained_ && ahead_.size() < n) {
            if (auto p = next_piece()) ahead_.push_back(std::move(*p));
            else if (eof_) drained_ = true;
            else return false;
        }
        return true;
    };
    if (!fill(1) || ahead_.empty() || (paragrapher_.needs_ahead(ahead_[0]) && !fill(5))) return std::nullopt;
    const std::vector<Word> piece = std::move(ahead_[0]);
    ahead_.pop_front();
    std::vector<Word> later;
    for (const auto &p : ahead_) later.insert(later.end(), p.begin(), p.end());
    return paragrapher_.format(*m_.para, piece, sentence_texts(later), lang().code);
}

std::optional<std::vector<Word>> Transcription::next_piece() {
    const LangInfo &lang = this->lang();
    const Model &asr = m_.asr;
    const ContextGraph *bias = bias_ ? &*bias_ : nullptr;
    const size_t n = frames();
    const auto wrap = [&](size_t f) { return std::max(open_, f > TURN ? f - TURN : 0); };
    for (;;) {
        const auto first = speech_from(open_);
        if (!first) {
            if (!eof_ && ctx_ == 0) open_at(n, 0); // silence need not be kept
            return std::nullopt;
        }
        const size_t cap_end = *first + CAP / FR;
        hear(cap_end + PAD + LOOKAHEAD);
        size_t b = *first, quiet = 0;
        bool eou = false;
        struct Heard { Compressed c; Encoded e; double until; };
        std::optional<Heard> pre; // what the head read, when it ended the sentence: the piece is decoded from it
        while (b < n && b < cap_end && quiet < LONG) {
            quiet = voiced(b) ? 0 : quiet + 1;
            b++;
            if (quiet != PAD || !asr.has_head()) continue;
            // 0.24 s into a pause: has the speaker finished? Then the piece ends at 0.48 s
            if (!eof_ && b + PAD + LOOKAHEAD > n) return std::nullopt;
            if (b <= asked_to_) continue;
            bool silent = true;
            for (size_t f = b; f < std::min<size_t>(b + PAD, n); f++) silent = silent && !voiced(f);
            if (!silent) continue;
            asked_to_ = b;
            std::optional<float> p;
            if (ctx_ == 0) {
                // the head needs the audio to end here, without the silence a decoding adds
                Compressed c = compress(audio(open_), flags(open_), b - open_, static_cast<int64_t>(open_));
                c.x.resize(c.map.size() * FR);
                if (auto e = asr.encode_audio(c.x, lang_)) {
                    p = asr.finished(*e, lang_);
                    if (p && *p > 0.5f) pre = Heard{std::move(c), std::move(*e), seconds(b)};
                }
            } else {
                const size_t from = wrap(b);
                p = m_.eou(Vec(audio(from), audio(b)), lang_);
            }
            if (p && *p > 0.5f) {
                b = std::min<size_t>(b + PAD, n);
                eou = true;
                break;
            }
        }
        const bool end = eou || quiet >= LONG || (complete_ && eof_ && b >= n); // the sentence is over
        // until the audio ends: wait for the piece's end and 1 s more
        if (!eof_ && ((!end && b < cap_end) || b + LOOKAHEAD > n)) return std::nullopt;
        const bool full = !end && b >= cap_end && (b < n || !eof_); // cut short: more speech may follow
        const bool last = !end && eof_ && b >= n;                   // the audio ends inside the sentence

        std::vector<Token> tk;
        std::vector<int64_t> map;
        if (pre) {
            tk = asr.search(pre->e, lang_, beam_, bias);
            map = std::move(pre->c.map);
        } else {
            const size_t a = std::max(open_ > ctx_ ? open_ - ctx_ : 0, base_);
            Compressed c = compress(audio(a), flags(a), b - a, static_cast<int64_t>(a));
            if (const auto e = asr.encode_audio(c.x, lang_)) tk = asr.search(*e, lang_, beam_, bias);
            map = std::move(c.map);
        }
        if (map.empty()) tk.clear();
        for (Token &t : tk) t.frame = static_cast<uint32_t>(map[std::min<size_t>(t.frame, map.size() - 1)]);
        std::vector<W> ws = words(asr.pieces, tk, 0.0);
        const double from = seconds(open_) - 0.02; // the left context's own words are dropped
        ws.erase(std::remove_if(ws.begin(), ws.end(), [&](const W &w) { return w.t < from; }), ws.end());
        if (pre && !ws.empty()) heard_until(ws.back(), pre->until);

        size_t keep = ws.size(), next = b, ctx = 0;
        if (!full || ws.size() < 2) {
            if (end) {
                if (!ws.empty() && !is_end(ws.back().w, lang)) ws.back().w = with_full_stop(ws.back().w, lang);
            } else if (last && !ws.empty() && open_end(ws.back().w, lang)) {
                // the head gives a full stop or "...", hearing at least 0.24 s of silence after the speech
                const size_t f = wrap(b);
                Vec turn(audio(f), audio(b));
                turn.resize(turn.size() + (PAD - std::min<size_t>(quiet, PAD)) * FR);
                if (const auto p = m_.eou(turn, lang_)) ws.back().w = close(ws.back().w, *p > 0.5f, lang);
            }
        } else {
            size_t j = ws.size() - 1;
            while (j-- > 0 && !is_end(ws[j].w, lang)) {}
            const bool sentence = j < ws.size();
            if (!sentence) j = longest_pause(ws).value_or(ws.size() - 2);
            keep = j + 1;
            next = cut(ws, j);
            ctx = sentence ? LOOKAHEAD : MAX_CTX;
        }
        next = std::max(next, open_ + 1);
        ws.resize(keep);
        if (ws.empty()) { open_at(next, ctx); continue; }
        const bool ended = is_end(ws.back().w, lang);
        if (ended_) ws[0].w = cap(ws[0].w);
        auto out = finish_words(balance_quotes(std::move(ws)), lang, last_end_, [&](int64_t f) {
            const auto u = static_cast<size_t>(f);
            return f >= 0 && u >= base_ && u < heard_ ? static_cast<int>(*flags(u)) : -1;
        });
        ended_ = ended;
        if (!out.empty()) last_end_ = static_cast<double>(out.back().end);
        open_at(next, ctx);
        return out;
    }
}

} // namespace tinyasrpp
