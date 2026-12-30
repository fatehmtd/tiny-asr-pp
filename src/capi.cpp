// The C API (include/tinyasrpp.h). No exception leaves this file.
#include "tinyasrpp.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include "file.h"
#include "gzip.h"
#include "lid.h"
#include "session.h"
#include "unicode.h"

using namespace tinyasrpp;

struct tinyasrpp_models : Models { using Models::Models; };
struct tinyasrpp_file { Transcription t; std::string out; };
struct tinyasrpp_lid : LanguageId { using LanguageId::LanguageId; };
struct tinyasrpp_session { Session s; std::string out; };

namespace {
void put_err(std::string_view e, char *err, size_t len) {
    if (!err || len == 0) return;
    size_t n = std::min(e.size(), len - 1);
    while (n > 0 && n < e.size() && (static_cast<unsigned char>(e[n]) & 0xc0) == 0x80) n--; // whole characters
    std::memcpy(err, e.data(), n);
    err[n] = '\0';
}

// f(), or `fail` with the reason in err.
template <class T, class F> T guarded(T fail, char *err, size_t len, const F &f) {
    try {
        return f();
    } catch (const std::bad_alloc &) {
        put_err("out of memory", err, len);
    } catch (const std::exception &e) {
        put_err(e.what(), err, len);
    } catch (...) {
        put_err("unknown error", err, len);
    }
    return fail;
}

// A string of the caller's; empty if null or not UTF-8.
std::string_view text(const char *s) { return s && valid_utf8(s) ? std::string_view(s) : std::string_view(); }

// f(the model file), unpacked first if it is gzip data
template <class F> auto unpacked(const uint8_t *p, size_t n, const F &f) {
    if (!is_gzip(p, n)) return f(p, n);
    const Bytes b = gunzip(p, n);
    return f(b.p.get(), b.n);
}

// The parts of a list of codes; no empty ones.
LanguageId::Codes codes(std::string_view list) {
    LanguageId::Codes out;
    while (!list.empty()) {
        const size_t n = std::min(list.find(','), list.size());
        if (const auto c = trim(list.substr(0, n)); !c.empty()) out.push_back(c);
        list.remove_prefix(std::min(n + 1, list.size()));
    }
    return out;
}

template <class R> void set_phrases(R &r, const char *const *phrases, size_t n, float score) {
    guarded(0, nullptr, 0, [&] {
        std::vector<std::string_view> v;
        for (size_t i = 0; phrases && i < n; i++) v.push_back(text(phrases[i]));
        r.set_phrases(v, score);
        return 0;
    });
}

template <class R> void set_context(R &r, const char *title, const char *description, const char *caption, float score) {
    guarded(0, nullptr, 0, [&] { r.set_texts({{text(title), 2.0f}, {text(caption), 1.3f}, {text(description), 1.0f}}, score); return 0; });
}

template <class M> void set_threads(M *m, tinyasrpp_parallel_for f, void *user, uint32_t threads) {
    if (m) guarded(0, nullptr, 0, [&] { m->exec = threads < 2 ? nullptr : f ? std::make_unique<par::Exec>(f, user, threads) : std::make_unique<par::Exec>(threads); return 0; });
}

// v with `dp` decimals, whatever the locale.
void put_fixed(std::string &o, double v, int dp) {
    const int scale = dp == 3 ? 1000 : 100;
    if (!std::isfinite(v)) v = 0;
    if (v < 0) o += '-';
    const auto n = static_cast<uint64_t>(std::fabs(v) * scale + 0.5);
    o += std::to_string(n / static_cast<uint64_t>(scale));
    o += '.';
    o += std::to_string(n % static_cast<uint64_t>(scale) + static_cast<uint64_t>(scale)).substr(1);
}

void put_string(std::string &o, const std::string &s) {
    o += '"';
    for (const char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20) { o += "\\u00"; o += "0123456789abcdef"[c >> 4]; o += "0123456789abcdef"[c & 15]; }
        else o += c;
    }
    o += '"';
}

void put_words(std::string &o, const std::vector<Word> &ws) {
    o += '[';
    for (size_t i = 0; i < ws.size(); i++) {
        o += i ? ",{\"text\":" : "{\"text\":";
        put_string(o, ws[i].text);
        o += ",\"start\":";
        put_fixed(o, ws[i].start, 2);
        o += ",\"end\":";
        put_fixed(o, ws[i].end, 2);
        if (ws[i].join) o += ",\"join\":true";
        o += ",\"confidence\":";
        put_fixed(o, ws[i].confidence, 3);
        o += '}';
    }
    o += ']';
}

const char *put_events(std::string &o, const std::vector<Event> &ev) {
    o = "[";
    for (const Event &e : ev) {
        if (o.size() > 1) o += ',';
        if (e.kind == Event::Eou) {
            o += "{\"type\":\"eou\",\"at\":";
            put_fixed(o, e.at, 2);
            o += ",\"p\":";
            put_fixed(o, e.p, 3);
        } else {
            o += e.kind == Event::Commit ? "{\"type\":\"commit\",\"words\":" : e.kind == Event::Replace ? "{\"type\":\"replace\",\"words\":" : "{\"type\":\"partial\",\"open\":";
            put_words(o, e.words);
            if (e.kind == Event::Partial) { o += ",\"tail\":"; put_words(o, e.tail); }
        }
        o += '}';
    }
    o += ']';
    return o.c_str();
}
} // namespace

extern "C" {

tinyasrpp_models *tinyasrpp_load(const uint8_t *asr, size_t asr_len, char *err, size_t err_len) {
    return guarded<tinyasrpp_models *>(nullptr, err, err_len, [&] {
        if (!asr) throw Error("no recognizer model");
        return new tinyasrpp_models(Tensors(asr, asr_len));
    });
}

tinyasrpp_models *tinyasrpp_load_file(const char *path, char *err, size_t err_len) {
    return guarded<tinyasrpp_models *>(nullptr, err, err_len, [&] {
        if (!path || !*path) throw Error("no recognizer model");
        return new tinyasrpp_models(Tensors(open_file(path)));
    });
}

int tinyasrpp_set_para(tinyasrpp_models *m, const uint8_t *para, size_t len, char *err, size_t err_len) {
    return guarded(0, err, err_len, [&] {
        if (!m) throw Error("no models");
        if (para && len) m->para = unpacked(para, len, [](const uint8_t *p, size_t n) { return TinyPar(p, n); });
        else m->para.reset();
        return 1;
    });
}

int tinyasrpp_set_para_file(tinyasrpp_models *m, const char *path, char *err, size_t err_len) {
    return guarded(0, err, err_len, [&] {
        std::vector<uint8_t> b;
        if (path && *path) {
            const File f = open_file(path);
            if (!f) throw Error("paragraph model: cannot open");
            uint8_t part[16384];
            while (const size_t n = std::fread(part, 1, sizeof part, f.get())) b.insert(b.end(), part, part + n);
            if (b.empty()) throw Error("paragraph model: cannot read");
        }
        return tinyasrpp_set_para(m, b.data(), b.size(), err, err_len);
    });
}

void tinyasrpp_free(tinyasrpp_models *m) { delete m; }
uint32_t tinyasrpp_chunk_ms(const tinyasrpp_models *m) { return m ? static_cast<uint32_t>(m->asr.chunk * 20) : 0; }
uint32_t tinyasrpp_lang_count(const tinyasrpp_models *m) { return m ? static_cast<uint32_t>(m->asr.langs.size()) : 0; }
const char *tinyasrpp_lang(const tinyasrpp_models *m, uint32_t i) { return m && i < m->asr.langs.size() ? m->asr.langs[i].code.c_str() : nullptr; }

void tinyasrpp_vad_thresholds(const tinyasrpp_models *m, float *on, float *off) {
    if (!m) return;
    if (on) *on = m->asr.vad_on;
    if (off) *off = m->asr.vad_off;
}

void tinyasrpp_set_threads(tinyasrpp_models *m, uint32_t threads) { set_threads(m, nullptr, nullptr, threads); }
void tinyasrpp_set_parallel_for(tinyasrpp_models *m, tinyasrpp_parallel_for f, void *user, uint32_t threads) { set_threads(m, f, user, f ? threads : 1); }
void tinyasrpp_lid_set_threads(tinyasrpp_lid *m, uint32_t threads) { set_threads(m, nullptr, nullptr, threads); }
void tinyasrpp_lid_set_parallel_for(tinyasrpp_lid *m, tinyasrpp_parallel_for f, void *user, uint32_t threads) { set_threads(m, f, user, f ? threads : 1); }

tinyasrpp_session *tinyasrpp_session_new(const tinyasrpp_models *m, const char *lang, double (*clock)(void), uint32_t beam, int low_cpu, char *err, size_t err_len) {
    return guarded<tinyasrpp_session *>(nullptr, err, err_len, [&] {
        if (!m) throw Error("no models");
        return new tinyasrpp_session{Session(*m, text(lang), clock, beam, low_cpu != 0), {}};
    });
}

const char *tinyasrpp_session_push(tinyasrpp_session *s, const float *pcm, size_t n, int voiced) {
    if (!s) return nullptr;
    return guarded<const char *>(nullptr, nullptr, 0, [&] { return put_events(s->out, s->s.push(pcm, pcm ? n : 0, voiced != 0)); });
}

const char *tinyasrpp_session_finish(tinyasrpp_session *s, int complete) {
    if (!s) return nullptr;
    return guarded<const char *>(nullptr, nullptr, 0, [&] { return put_events(s->out, s->s.finish(complete != 0)); });
}

const char *tinyasrpp_session_lang(const tinyasrpp_session *s) { return s ? s->s.lang().code.c_str() : nullptr; }
void tinyasrpp_session_set_phrases(tinyasrpp_session *s, const char *const *phrases, size_t n, float score) { if (s) set_phrases(s->s, phrases, n, score); }
void tinyasrpp_session_set_context(tinyasrpp_session *s, const char *title, const char *description, const char *caption, float score) {
    if (s) set_context(s->s, title, description, caption, score);
}
void tinyasrpp_session_free(tinyasrpp_session *s) { delete s; }

tinyasrpp_file *tinyasrpp_file_new(const tinyasrpp_models *m, const char *lang, uint32_t beam, char *err, size_t err_len) {
    return guarded<tinyasrpp_file *>(nullptr, err, err_len, [&] {
        if (!m) throw Error("no models");
        return new tinyasrpp_file{Transcription(*m, text(lang), beam), {}};
    });
}

void tinyasrpp_file_push(tinyasrpp_file *f, const float *pcm, size_t n, int voiced) {
    if (f && pcm) guarded(0, nullptr, 0, [&] { f->t.push(pcm, n, voiced != 0); return 0; });
}

void tinyasrpp_file_finish(tinyasrpp_file *f, int complete) {
    if (f) guarded(0, nullptr, 0, [&] { f->t.finish(complete != 0); return 0; });
}

const char *tinyasrpp_file_next(tinyasrpp_file *f) {
    if (!f) return nullptr;
    return guarded<const char *>(nullptr, nullptr, 0, [&]() -> const char * {
        const auto ws = f->t.next();
        if (!ws) return nullptr;
        f->out.clear();
        put_words(f->out, *ws);
        return f->out.c_str();
    });
}

const char *tinyasrpp_file_lang(const tinyasrpp_file *f) { return f ? f->t.lang().code.c_str() : nullptr; }
float tinyasrpp_file_position(const tinyasrpp_file *f) { return f ? f->t.position() : -1.0f; }
float tinyasrpp_file_progress(const tinyasrpp_file *f) {
    if (!f) return -1.0f;
    const float d = f->t.duration();
    return d > 0 ? std::min(f->t.position() / d, 1.0f) : 0.0f;
}
void tinyasrpp_file_set_phrases(tinyasrpp_file *f, const char *const *phrases, size_t n, float score) { if (f) set_phrases(f->t, phrases, n, score); }
void tinyasrpp_file_set_context(tinyasrpp_file *f, const char *title, const char *description, const char *caption, float score) {
    if (f) set_context(f->t, title, description, caption, score);
}
void tinyasrpp_file_free(tinyasrpp_file *f) { delete f; }

tinyasrpp_lid *tinyasrpp_lid_load(const uint8_t *model, size_t len) {
    return guarded<tinyasrpp_lid *>(nullptr, nullptr, 0, [&] { return model ? unpacked(model, len, [](const uint8_t *p, size_t n) { return new tinyasrpp_lid(p, n); }) : nullptr; });
}
void tinyasrpp_lid_free(tinyasrpp_lid *m) { delete m; }
uint32_t tinyasrpp_lid_num_languages(const tinyasrpp_lid *m) { return m ? static_cast<uint32_t>(m->langs.size()) : 0; }
const char *tinyasrpp_lid_language(const tinyasrpp_lid *m, uint32_t i) { return m && i < m->langs.size() ? m->langs[i].c_str() : nullptr; }

int32_t tinyasrpp_lid_detect(const tinyasrpp_lid *m, const float *audio, size_t n, const char *candidates, char *lang_out, size_t lang_len, float *p_out) {
    if (!lang_out || lang_len == 0) return -1;
    *lang_out = '\0';
    if (!m || !audio || (candidates && !valid_utf8(candidates))) return -1;
    return guarded(-1, nullptr, 0, [&] {
        const auto r = m->detect(audio, n, codes(text(candidates)));
        if (!r) return 0;
        if (r->first.size() >= lang_len) return -1;
        std::memcpy(lang_out, r->first.c_str(), r->first.size() + 1);
        if (p_out) *p_out = r->second;
        return 1;
    });
}

int32_t tinyasrpp_lid_predict(const tinyasrpp_lid *m, const float *audio, size_t n, uint32_t sample_rate, int32_t exact, float *probs_out) {
    if (!m || !audio || !probs_out || sample_rate < MIN_RATE || sample_rate > MAX_RATE) return -1;
    return guarded(-1, nullptr, 0, [&] {
        const Vec p = m->predict(audio, n, sample_rate, exact != 0);
        std::copy(p.begin(), p.end(), probs_out);
        return 0;
    });
}

int32_t tinyasrpp_lid_restrict(const tinyasrpp_lid *m, const float *probs, const char *langs, float *out) {
    if (!m || !probs || !out) return -1;
    return guarded(-1, nullptr, 0, [&] {
        const Vec p = m->limit(Vec(probs, probs + m->langs.size()), codes(text(langs)));
        std::copy(p.begin(), p.end(), out);
        return 0;
    });
}

} // extern "C"
