#include "model.h"
#include <cmath>
#include "context.h"
#include "layers.h"
#include "text.h"
#include "unicode.h"
#include "zapformer.h"
#include "zipformer.h"

namespace tinyasrpp {
namespace {
constexpr size_t HEAD_K = 50;     // encoder frames the end-of-turn head reads
constexpr size_t MAX_SYMBOLS = 3; // RNN-T greedy: tokens per frame at most
constexpr size_t TDT_MAX_SYM = 5; // TDT: zero-duration tokens in a row before the search is forced on

// The order of f32::total_cmp: NaN has a place, so that sorting by scores is always defined.
int32_t total(float x) {
    const uint32_t b = bits_of(x);
    return static_cast<int32_t>(b ^ (b >> 31 ? 0x7fffffffu : 0u));
}

// erf (Abramowitz & Stegun 7.1.26), as the head was trained with
float erf_f(float x) {
    const float t = 1.0f / (1.0f + 0.3275911f * std::fabs(x));
    const float y = 1.0f - (((((1.0614054f * t - 1.4531521f) * t) + 1.4214137f) * t - 0.28449674f) * t + 0.2548296f) * t * exp_f(-x * x);
    return x < 0.0f ? -y : y;
}
void gelu(Vec &x) { for (float &v : x) v = 0.5f * v * (1.0f + erf_f(v * 0.70710678118654752440f)); }

size_t argmax(const float *v, size_t n, size_t from = 0) {
    size_t a = from;
    for (size_t j = from; j < n; j++) if (v[j] > v[a]) a = j;
    return a;
}

struct Head {
    Linear e, att, d, out0, out2;
    Vec pos; // HEAD_K x hidden
    Head(Tensors &w, size_t enc_dim, size_t dec_dim) {
        e = w.linear("eou_head.e.0", true, 0, enc_dim);
        d = w.linear("eou_head.d.0", true, 0, dec_dim);
        out0 = w.linear("eou_head.out.0", true, 0, 2 * e.n() + d.n());
        pos = w.vec("eou_head.pos", HEAD_K * e.n());
        att = w.linear("eou_head.att", true, 1, e.n());
        out2 = w.linear("eou_head.out.2", true, 0, out0.n());
    }
    // The last `valid` (1..=HEAD_K) encoder frames and the decoder output before the joiner.
    float prob(const float *enc, size_t valid, const Vec &dec) const {
        Vec h = e.apply(enc, valid);
        gelu(h);
        const size_t hd = e.n();
        for (size_t i = 0; i < valid; i++) add(&h[i * hd], &pos[(HEAD_K - valid + i) * hd], hd);
        Vec wts = att.apply(h, valid);
        const float m = wts[argmax(wts.data(), valid)];
        float z = 0;
        for (float &v : wts) { v = exp_f(v - m); z += v; }
        Vec x(2 * hd);
        for (size_t i = 0; i < valid; i++) for (size_t j = 0; j < hd; j++) x[j] += wts[i] / z * h[i * hd + j];
        std::copy_n(&h[(valid - 1) * hd], hd, &x[hd]);
        Vec dd = d.apply(dec, 1);
        gelu(dd);
        x.insert(x.end(), dd.begin(), dd.end());
        Vec y = out0.apply(x, 1);
        gelu(y);
        return sigmoid(out2.apply(y, 1)[0]);
    }
};

// Hybrid decoder: an LSTM over the whole token history, added to the stateless output through a gate.
struct Lstm {
    Linear ih, hh, proj;
    float gate;
    size_t n;
    // Row i of the gate sums g (4 n each) moves h[i], c[i] on.
    void step(const float *g, Vec &h, Vec &c) const { loops().lstm(g, c.data(), h.data(), n); }
};

struct DecConv2 { // second, gated convolution of the decoder
    size_t k2;
    Vec dw_w, dw_b;
    Linear in, out;
    float gate;
};

struct Joiner {
    Linear enc, dec;
    struct Out { Linear w; std::vector<uint32_t> ids; };
    std::vector<Out> out; // per language: the rows of the ids it may write
};

// Token embeddings: f32, or int8 rows with a scale each.
struct Embedding {
    size_t dim = 0;
    Vec f;
    std::vector<int8_t> q;
    Vec s;
    void row(uint32_t id, float *out) const {
        if (!f.empty()) { std::copy_n(&f[id * dim], dim, out); return; }
        for (size_t i = 0; i < dim; i++) out[i] = static_cast<float>(q[id * dim + i]) * s[id];
    }
};

struct Hyp {
    Decoding dec;
    float logp = 0;
    std::vector<Token> toks;
    bool pending = false; // the last token is not in `dec` yet
    uint16_t ctx = 0;
};

bool same_text(const Hyp &a, const Hyp &b) {
    if (a.toks.size() != b.toks.size()) return false;
    for (size_t i = 0; i < a.toks.size(); i++) if (a.toks[i].id != b.toks[i].id) return false;
    return true;
}

// Into the list, or merged with the hypothesis of the same text there.
void push(std::vector<Hyp> &list, Hyp h) {
    for (Hyp &o : list)
        if (same_text(o, h)) {
            const float a = std::max(o.logp, h.logp), b = std::min(o.logp, h.logp);
            o.logp = a + std::log(1.0f + exp_f(b - a));
            return;
        }
    list.push_back(std::move(h));
}

std::vector<Token> best(const std::vector<Hyp> &hyps) {
    const Hyp *b = nullptr;
    for (const Hyp &h : hyps) if (!b || total(h.logp) >= total(b->logp)) b = &h;
    return b ? b->toks : std::vector<Token>();
}

// LSTM input products by token, for one search: the newest 64.
struct IhCache {
    std::vector<std::pair<uint32_t, Vec>> rows;
    const Vec *get(uint32_t id) const {
        for (const auto &r : rows) if (r.first == id) return &r.second;
        return nullptr;
    }
    void put(uint32_t id, const float *g, size_t n) {
        if (rows.size() == 64) rows.erase(rows.begin());
        rows.emplace_back(id, Vec(g, g + n));
    }
};

std::vector<LangInfo> read_langs(const Tensors &w, size_t n) {
    std::vector<LangInfo> out;
    for (size_t k = 0; k < n; k++) {
        const std::string p = "lang." + std::to_string(k);
        const auto get = [&](const char *key) { const std::string *s = w.text_of(p + key); return s ? *s : std::string(); };
        LangInfo l;
        l.code = get("");
        if (l.code.empty()) throw Error(SETTING);
        size_t i = 0;
        const std::string stop = get(".full_stop"), quotes = get(".quotes"), units = get(".units");
        if (!stop.empty()) l.full_stop = next_char(stop, i);
        i = 0;
        if (!quotes.empty()) {
            const char32_t a = next_char(quotes, i);
            if (i < quotes.size()) l.quotes = {a, next_char(quotes, i)};
        }
        l.own = get(".own");
        const auto syllables = w.cfg.find(p + ".syllables");
        if (syllables != w.cfg.end() && syllables->second != 0) l.units = Units::Khmer;
        if (units == "char") l.units = Units::Char;
        else if (units == "khmer") l.units = Units::Khmer;
        else if (units == "word") l.units = Units::Word;
        else if (w.text_of(p + ".units")) throw Error("model file: unknown lang.K.units");
        l.ends = get(".ends");
        l.trim = get(".trim");
        if (stop.empty() && l.ends.empty()) own_marks(l);
        out.push_back(std::move(l));
    }
    return out;
}

// A speech probability among the text settings: digits with a point. Not strtof, which follows the host's locale.
std::optional<float> probability(const Tensors &w, const char *k) {
    const std::string *s = w.text_of(k);
    if (!s) return std::nullopt;
    double v = 0, unit = 0;
    size_t digits = 0;
    for (const char c : *s) {
        if (c == '.' && unit == 0) { unit = 1; continue; }
        if (c < '0' || c > '9' || ++digits > 15) throw Error(SETTING);
        v = v * 10 + (c - '0');
        unit *= 10;
    }
    if (unit > 0) v /= unit;
    if (digits == 0 || v > 1) throw Error(SETTING);
    return static_cast<float>(v);
}
} // namespace

struct Model::Impl {
    std::optional<Zipformer> zip; // or
    std::optional<Zapformer> zap;
    std::optional<Head> head;
    std::vector<Vec> lang_vec;
    std::vector<Vec> lang_dec; // per language, added to the decoder output (empty in older files)
    Embedding emb;
    Vec dec_conv; // (dim / 4) x k1 x 4 inputs x 4 outputs
    std::optional<DecConv2> conv2;
    size_t dec_dim = 0, context = 0;
    Joiner joiner;
    std::optional<Lstm> lstm;
    std::optional<Linear> dur; // token durations; without: RNN-T

    size_t enc_dim() const { return zip ? zip->dim_out() : zap->dim_out(); }

    // The first convolution of the last `context` tokens (and the depthwise one, into dw).
    void conv(const std::vector<uint32_t> &ctx, float *y, float *dw) const {
        const size_t d = dec_dim, k2 = conv2 ? conv2->k2 : 1, k1 = context + 1 - k2;
        Vec rows(context * d), h(k2 * d);
        for (size_t i = 0; i < context; i++) emb.row(ctx[ctx.size() - context + i], &rows[i * d]);
        for (size_t t = 0; t < k2; t++) loops().dec_conv(dec_conv.data(), &rows[t * d], d, k1, &h[t * d]);
        if (conv2)
            for (size_t o = 0; o < d; o++) {
                float a = conv2->dw_b[o];
                for (size_t t = 0; t < k2; t++) a += conv2->dw_w[o * k2 + t] * h[t * d + o];
                dw[o] = a;
            }
        std::copy_n(&h[(k2 - 1) * d], d, y);
    }

    // Decoder output (n x dec_dim) for n histories, without the LSTM.
    Vec decoder(const std::vector<const std::vector<uint32_t> *> &ctxs) const {
        const size_t n = ctxs.size(), d = dec_dim;
        Vec y(n * d), dw(conv2 ? n * d : 1);
        for (size_t b = 0; b < n; b++) conv(*ctxs[b], &y[b * d], &dw[conv2 ? b * d : 0]);
        if (conv2) {
            const Vec vg = conv2->in.apply(dw, n);
            const size_t half = d / 2;
            Vec mid(n * half);
            for (size_t b = 0; b < n; b++)
                for (size_t j = 0; j < half; j++) { const float g = vg[b * d + half + j]; mid[b * half + j] = vg[b * d + j] * (g * sigmoid(g)); }
            const Vec r = conv2->out.apply(mid, n);
            for (size_t o = 0; o < n * d; o++) y[o] += conv2->gate * r[o];
        }
        return y;
    }

    // Emits ids[i] in decs[i]: history, LSTM and projected output, as one batch.
    void advance(const std::vector<Decoding *> &decs, const std::vector<uint32_t> &ids, IhCache *cache) const {
        const size_t n = decs.size();
        if (n == 0) return;
        for (size_t i = 0; i < n; i++) decs[i]->ctx.push_back(ids[i]);
        if (lstm) {
            const size_t gn = 4 * lstm->n;
            // the input part depends on the token alone
            std::vector<uint32_t> fresh;
            for (uint32_t id : ids) if (!(cache && cache->get(id)) && std::find(fresh.begin(), fresh.end(), id) == fresh.end()) fresh.push_back(id);
            Vec x(fresh.size() * dec_dim), gi, g(n * gn), hs;
            for (size_t j = 0; j < fresh.size(); j++) emb.row(fresh[j], &x[j * dec_dim]);
            if (!fresh.empty()) gi = lstm->ih.apply(x, fresh.size());
            for (size_t i = 0; i < n; i++) {
                const size_t j = static_cast<size_t>(std::find(fresh.begin(), fresh.end(), ids[i]) - fresh.begin());
                std::copy_n(j < fresh.size() ? &gi[j * gn] : cache->get(ids[i])->data(), gn, &g[i * gn]);
                hs.insert(hs.end(), decs[i]->h.begin(), decs[i]->h.end());
            }
            if (cache) for (size_t j = 0; j < fresh.size(); j++) cache->put(fresh[j], &gi[j * gn], gn);
            const Vec r = lstm->hh.apply(hs, n);
            add(g.data(), r.data(), g.size());
            for (size_t i = 0; i < n; i++) lstm->step(&g[i * gn], decs[i]->h, decs[i]->c);
        }
        project(decs);
    }

    // The decoder output of each, projected for the joiner.
    void project(const std::vector<Decoding *> &decs) const {
        const size_t n = decs.size(), d = dec_dim;
        std::vector<const std::vector<uint32_t> *> ctxs;
        for (const Decoding *dec : decs) ctxs.push_back(&dec->ctx);
        Vec y = decoder(ctxs);
        if (lstm) {
            Vec hs;
            for (const Decoding *dec : decs) hs.insert(hs.end(), dec->h.begin(), dec->h.end());
            const Vec p = lstm->proj.apply(hs, n);
            for (size_t i = 0; i < y.size(); i++) y[i] += lstm->gate * p[i];
        }
        if (!lang_dec.empty()) for (size_t i = 0; i < n; i++) add(&y[i * d], lang_dec[decs[i]->lang].data(), d);
        const Vec o = joiner.dec.apply(y, n);
        const size_t jd = joiner.dec.n();
        for (size_t i = 0; i < n; i++) decs[i]->out.assign(&o[i * jd], &o[i * jd] + jd);
    }

    Decoding start(size_t lang) const {
        Decoding r;
        r.ctx.assign(context, 0);
        r.lang = lang;
        if (lstm) { // in training the LSTM has seen a blank first
            r.h.resize(lstm->n);
            r.c.resize(lstm->n);
            lstm_step(0, r.h, r.c);
        }
        project({&r});
        return r;
    }

    void lstm_step(uint32_t id, Vec &h, Vec &c) const {
        Vec x(dec_dim);
        emb.row(id, x.data());
        Vec g = lstm->ih.apply(x, 1);
        const Vec r = lstm->hh.apply(h, 1);
        add(g.data(), r.data(), g.size());
        lstm->step(g.data(), h, c);
    }

    // Joiner hidden (rows) of every hypothesis at frame i of the projected encoder output.
    Vec joint(const Vec &ep, size_t i, const std::vector<Hyp> &hyps) const {
        const size_t jd = joiner.enc.n();
        Vec h(hyps.size() * jd);
        for (size_t b = 0; b < hyps.size(); b++) loops().tanh_add(&h[b * jd], &ep[i * jd], hyps[b].dec.out.data(), jd);
        return h;
    }

    std::vector<Token> greedy(const float *enc, size_t t, Decoding &dec, uint32_t frame0) const {
        std::vector<Token> toks;
        const Vec ep = joiner.enc.apply(enc, t);
        const size_t jd = joiner.enc.n();
        const Joiner::Out &out = joiner.out[dec.lang];
        Vec h(jd);
        const auto emit = [&](const Vec &logit, size_t at, size_t i) {
            const float m = logit[at];
            toks.push_back({out.ids[at], frame0 + static_cast<uint32_t>(i), m - log_sum_exp(logit.data(), logit.size(), m)});
            advance({&dec}, {out.ids[at]}, nullptr);
        };
        if (!dur) {
            for (size_t i = 0; i < t; i++)
                for (size_t s = 0; s < MAX_SYMBOLS; s++) {
                    loops().tanh_add(h.data(), &ep[i * jd], dec.out.data(), jd);
                    const Vec logit = out.w.apply(h, 1);
                    const size_t at = argmax(logit.data(), logit.size());
                    if (out.ids[at] == 0) break;
                    emit(logit, at, i);
                }
            return toks;
        }
        // TDT: after a token or blank the search moves on by the predicted duration, a blank by at least one frame
        size_t i = dec.skip;
        while (i < t) {
            loops().tanh_add(h.data(), &ep[i * jd], dec.out.data(), jd);
            const Vec logit = out.w.apply(h, 1), dl = dur->apply(h, 1);
            const size_t at = argmax(logit.data(), logit.size());
            size_t d;
            if (out.ids[at] == 0) {
                d = argmax(dl.data(), dl.size(), 1);
                dec.run = 0;
            } else {
                d = argmax(dl.data(), dl.size());
                emit(logit, at, i);
                dec.run = d == 0 ? dec.run + 1 : 0;
                if (dec.run >= TDT_MAX_SYM) { d = 1; dec.run = 0; }
            }
            i += d;
        }
        dec.skip = i - t;
        return toks;
    }

    void advance_pending(std::vector<Hyp> &hyps, IhCache &cache) const {
        std::vector<Decoding *> decs;
        std::vector<uint32_t> ids;
        for (Hyp &h : hyps) if (h.pending) { h.pending = false; decs.push_back(&h.dec); ids.push_back(h.toks.back().id); }
        advance(decs, ids, &cache);
    }

    static float bias_of(const ContextGraph *ctx, const Hyp &h, uint32_t id) { return ctx && id != 0 ? ctx->delta(h.ctx, id) : 0.0f; }
    static void take(const ContextGraph *ctx, Hyp &h, const Token &t) {
        if (ctx) h.ctx = ctx->step(h.ctx, t.id).first;
        h.toks.push_back(t);
        h.pending = true;
    }

    // Keeps the `beam` best (score first), in order; an equal score goes after the ones already there.
    template <class C> static void keep_best(std::vector<C> &list, size_t beam, const C &c) {
        if (list.size() >= beam && total(c.score) <= total(list.back().score)) return;
        auto at = list.begin();
        while (at != list.end() && total(c.score) <= total(at->score)) ++at;
        list.insert(at, c);
        if (list.size() > beam) list.pop_back();
    }

    // icefall's modified_beam_search: at most one token per frame, hypotheses with the same text merged.
    std::vector<Token> beam_rnnt(const float *enc, size_t t, size_t lang, size_t beam, const ContextGraph *ctx) const {
        struct Cand { float score; size_t hyp, k; float logp; };
        const Vec ep = joiner.enc.apply(enc, t);
        const Joiner::Out &out = joiner.out[lang];
        IhCache cache;
        std::vector<Hyp> hyps(1);
        hyps[0].dec = start(lang);
        std::vector<Cand> cand;
        for (size_t i = 0; i < t; i++) {
            const Vec lg = out.w.apply(joint(ep, i, hyps), hyps.size());
            const size_t vn = out.ids.size();
            cand.clear();
            for (size_t hi = 0; hi < hyps.size(); hi++) {
                const float *logit = &lg[hi * vn];
                const float lse = log_sum_exp(logit, vn, logit[argmax(logit, vn)]);
                for (size_t k = 0; k < vn; k++) {
                    float score = hyps[hi].logp + logit[k] - lse;
                    if (ctx) score += bias_of(ctx, hyps[hi], out.ids[k]);
                    keep_best(cand, beam, Cand{score, hi, k, logit[k] - lse});
                }
            }
            std::vector<Hyp> next;
            for (const Cand &c : cand) {
                Hyp h = hyps[c.hyp];
                h.logp = c.score;
                if (out.ids[c.k] != 0) take(ctx, h, {out.ids[c.k], static_cast<uint32_t>(i), c.logp});
                push(next, std::move(h));
            }
            advance_pending(next, cache);
            hyps = std::move(next);
        }
        if (ctx) for (Hyp &h : hyps) h.logp += ctx->finalize(h.ctx);
        return best(hyps);
    }

    // Beam search over tokens and durations: hypotheses wait at the frame their last duration took them to.
    std::vector<Token> beam_tdt(const float *enc, size_t t, size_t lang, size_t beam, const ContextGraph *ctx) const {
        struct Top { float score; size_t k; };
        struct Cand { float score; size_t k, d; };
        if (t == 0) return {};
        const Vec ep = joiner.enc.apply(enc, t);
        const Joiner::Out &out = joiner.out[lang];
        IhCache cache;
        std::vector<std::vector<Hyp>> buckets(t);
        std::vector<Hyp> done;
        std::vector<Top> top;
        std::vector<Cand> cand;
        const auto log_softmax = [](float *v, size_t n) {
            const float lse = log_sum_exp(v, n, v[argmax(v, n)]);
            for (size_t j = 0; j < n; j++) v[j] -= lse;
        };
        buckets[0].resize(1);
        buckets[0][0].dec = start(lang);
        for (size_t i = 0; i < t; i++) {
            std::vector<Hyp> cur = std::move(buckets[i]);
            const auto to = [&](size_t d) -> std::vector<Hyp> & { return i + d >= t ? done : buckets[i + d]; };
            for (size_t round = 0; round <= TDT_MAX_SYM && !cur.empty(); round++) {
                // the best `beam` go on; only they take the decoder step
                const size_t keep = std::min(beam, cur.size());
                for (size_t j = 0; j < keep; j++) {
                    size_t b = j;
                    for (size_t m = j + 1; m < cur.size(); m++) if (total(cur[m].logp) > total(cur[b].logp)) b = m;
                    if (b != j) std::swap(cur[j], cur[b]);
                }
                cur.resize(keep);
                advance_pending(cur, cache);
                const Vec h = joint(ep, i, cur);
                Vec lt = out.w.apply(h, keep), ld = dur->apply(h, keep);
                const size_t vn = out.ids.size(), dn = dur->n();
                std::vector<Hyp> stay; // zero-duration tokens: this frame again
                for (size_t hi = 0; hi < keep; hi++) {
                    const Hyp &hy = cur[hi];
                    float *tok = &lt[hi * vn], *du = &ld[hi * dn];
                    log_softmax(tok, vn);
                    log_softmax(du, dn);
                    // this hypothesis' best `beam` (token, duration) pairs
                    const size_t kk = std::min(beam, vn);
                    top.clear();
                    for (size_t k = 0; k < vn; k++) {
                        const float v = ctx && out.ids[k] != 0 ? tok[k] + bias_of(ctx, hy, out.ids[k]) : tok[k];
                        if (top.size() >= kk && !(v > top.back().score)) continue;
                        auto at = top.begin();
                        while (at != top.end() && !(v > at->score)) ++at;
                        top.insert(at, Top{v, k});
                        if (top.size() > kk) top.pop_back();
                    }
                    cand.clear();
                    for (const Top &c : top)
                        for (size_t d = out.ids[c.k] == 0 ? 1 : 0; d < dn; d++) keep_best(cand, beam, Cand{hy.logp + c.score + du[d], c.k, d});
                    for (const Cand &c : cand) {
                        Hyp nh = hy;
                        nh.logp = c.score;
                        if (out.ids[c.k] != 0) take(ctx, nh, {out.ids[c.k], static_cast<uint32_t>(i), tok[c.k]});
                        push(c.d == 0 ? stay : to(c.d), std::move(nh));
                    }
                }
                cur = std::move(stay);
            }
            advance_pending(cur, cache); // still here after all rounds: forced on
            for (Hyp &h : cur) push(to(1), std::move(h));
        }
        if (ctx) for (Hyp &h : done) h.logp += ctx->finalize(h.ctx);
        return best(done);
    }

    // P(the speaker has finished) after these frames and their (greedy) tokens.
    float finished(const Encoded &e, const std::vector<Token> &toks) const {
        std::vector<uint32_t> ctx(context, 0);
        for (const Token &t : toks) if (t.id != EOU_TOKEN) ctx.push_back(t.id);
        Vec y = decoder({&ctx});
        if (lstm) {
            Vec h(lstm->n), c(lstm->n);
            for (size_t i = context - 1; i < ctx.size(); i++) lstm_step(ctx[i], h, c); // from one blank on
            const Vec p = lstm->proj.apply(h, 1);
            for (size_t i = 0; i < y.size(); i++) y[i] += lstm->gate * p[i];
        }
        const size_t n = std::min(e.frames, HEAD_K);
        return head->prob(&e.x[(e.frames - n) * enc_dim()], n, y);
    }

    void load_decoder(Tensors &w, size_t n);
    void load_joiner(Tensors &w, const std::vector<LangInfo> &langs, const std::vector<std::string> &pieces, size_t vocabulary);
};

void Model::Impl::load_decoder(Tensors &w, size_t n) {
    context = w.setting("context", 1, 16);
    const Tensor e = w.take("decoder.embedding.weight");
    const size_t rows = e.rows(), d = dec_dim = emb.dim = e.cols();
    if (e.dims.size() < 2 || d == 0 || d % 4 != 0 || rows == 0) throw Error(SHAPE);
    if (e.per_row(d)) {
        for (size_t i = 0; i < rows * d; i++) emb.q.push_back(static_cast<int8_t>(e.code(i / d, i % d)));
        emb.s = e.scales;
    } else emb.f = e.floats();

    const size_t k2 = w.cfg.count("dec_conv2_k") ? w.setting("dec_conv2_k", 0, 16) : 0;
    if (k2 > 1 && context < k2) throw Error(SETTING);
    const size_t k1 = k2 > 1 ? context + 1 - k2 : context;
    const Vec raw = w.vec("decoder.conv.weight", d * 4 * k1);
    dec_conv.resize(raw.size());
    for (size_t o = 0; o < d; o++)
        for (size_t i = 0; i < 4; i++)
            for (size_t k = 0; k < k1; k++) dec_conv[((o / 4) * k1 + k) * 16 + i * 4 + o % 4] = raw[(o * 4 + i) * k1 + k];
    if (k2 > 1) {
        DecConv2 c{k2, w.vec("decoder.conv2_dw.weight", d * k2), w.vec("decoder.conv2_dw.bias", d), {}, {}, 0};
        c.in = w.linear("decoder.conv2_in", true, d, d);
        c.out = w.linear("decoder.conv2_out", false, d, d / 2);
        c.gate = w.scalar("decoder.conv2_gate.g");
        if (!std::isfinite(c.gate)) throw Error(SHAPE);
        conv2 = std::move(c);
    }
    if (w.has("lang_dec.weight")) {
        const Vec v = w.take("lang_dec.weight").floats();
        if (v.size() < n * d) throw Error(SHAPE);
        for (size_t k = 0; k < n; k++) lang_dec.emplace_back(&v[k * d], &v[k * d] + d);
    }
    if (w.has("decoder.lstm.weight_ih_l0")) {
        const Vec b2 = w.vec_in("decoder.lstm.bias_hh_l0", 4, 1 << 16);
        const size_t h = b2.size() / 4;
        if (b2.size() % 4 != 0) throw Error(SHAPE);
        Vec b = w.vec("decoder.lstm.bias_ih_l0", 4 * h);
        add(b.data(), b2.data(), b.size());
        Lstm l{w.linear_named("decoder.lstm.weight_ih_l0", "", 4 * h, d), w.linear_named("decoder.lstm.weight_hh_l0", "", 4 * h, h),
               w.linear_named("decoder.lstm_proj.weight", "", d, h), w.scalar("decoder.lstm_gate_m.g"), h};
        l.ih.b = std::move(b);
        lstm = std::move(l);
    }
}

void Model::Impl::load_joiner(Tensors &w, const std::vector<LangInfo> &langs, const std::vector<std::string> &pieces, size_t vocabulary) {
    // every id a language can write (< shared + n * size) needs an output row and an embedding
    const size_t shared = w.setting("shared", 0, 1 << 16), size = w.setting("lang_size", 0, 1 << 16), n = langs.size();
    joiner.enc = w.linear("joiner.encoder_proj", true, 0, enc_dim());
    const size_t jd = joiner.enc.n();
    const Tensor t = w.take("joiner.output_linear.weight");
    const size_t vocab = t.rows();
    if (vocab == 0 || t.cols() != jd || shared + size == 0 || shared + n * size > vocab || vocab > vocabulary) throw Error(SHAPE);
    const Vec f = t.per_row(jd) ? Vec() : t.floats();
    const Vec b = w.vec("joiner.output_linear.bias", vocab);
    // "first_block_all" = 0: the first block is the first language's own, not English for every language
    const auto first_all = w.cfg.find("first_block_all");
    const bool first_for_all = first_all == w.cfg.end() || first_all->second != 0;
    for (size_t k = 0; k < n; k++) {
        // the shared block, the first one and the language's own, without pieces that have a letter of another language
        std::string theirs;
        for (const LangInfo &l : langs) for (size_t i = 0; i < l.own.size();) { const char32_t c = next_char(l.own, i); if (!contains(langs[k].own, c)) append(theirs, c); }
        Joiner::Out o;
        const auto take = [&](size_t from, size_t to) {
            for (size_t id = from; id < to; id++) {
                bool skip = false;
                if (!theirs.empty() && id < pieces.size()) for (size_t i = 0; i < pieces[id].size() && !skip;) skip = contains(theirs, next_char(pieces[id], i));
                if (!skip) o.ids.push_back(static_cast<uint32_t>(id));
            }
        };
        take(0, first_for_all || k == 0 ? shared + size : shared);
        if (k != 0) take(shared + k * size, shared + (k + 1) * size);
        if (o.ids.empty() || o.ids[0] != 0) throw Error(SHAPE); // the blank is every language's first output
        if (f.empty()) {
            o.w.i8.emplace(o.ids.size(), jd, [&](size_t j, size_t p) { return t.code(o.ids[j], p); }, [&](size_t j) { return t.scale(o.ids[j], 0); });
        } else {
            Vec rows;
            for (uint32_t id : o.ids) rows.insert(rows.end(), &f[id * jd], &f[id * jd] + jd);
            o.w.f = Packed::from_rows(rows.data(), o.ids.size(), jd, jd);
        }
        for (uint32_t id : o.ids) o.w.b.push_back(b[id]);
        joiner.out.push_back(std::move(o));
    }
    joiner.dec = w.linear("joiner.decoder_proj", true, jd, dec_dim);
    if (w.has("joiner.duration_linear.weight")) {
        dur = w.linear("joiner.duration_linear", true, 0, jd);
        if (dur->n() < 2) throw Error(SHAPE);
    }
}

Model::Model(Tensors w) : p_(std::make_unique<Impl>()) {
    left = w.setting("left_context", 0, 1024);
    chunk = w.setting("chunk", 1, 512);
    const std::string *arch = w.text_of("arch");
    const auto arch_id = w.cfg.find("arch");
    if ((arch && *arch == "zapformer") || (arch_id != w.cfg.end() && arch_id->second == 1)) p_->zap.emplace(w);
    else p_->zip.emplace(w);
    const size_t n = w.setting("n_langs", 1, 256), d0 = p_->zip ? p_->zip->dim_in() : p_->zap->dim_in();
    langs = read_langs(w, n);
    pieces = std::move(w.pieces);
    const Vec le = w.take("lang_embed.weight").floats();
    if (le.size() < n * d0) throw Error(SHAPE);
    for (size_t k = 0; k < n; k++) p_->lang_vec.emplace_back(&le[k * d0], &le[k * d0] + d0);
    p_->load_decoder(w, n);
    const size_t vocabulary = (p_->emb.f.empty() ? p_->emb.q.size() : p_->emb.f.size()) / p_->dec_dim;
    p_->load_joiner(w, langs, pieces, vocabulary);
    if (w.has("eou_head.e.0.weight")) p_->head.emplace(w, p_->enc_dim(), p_->dec_dim);
    const auto on = probability(w, "vad_on"), off = probability(w, "vad_off");
    if (on) { vad_on = *on; vad_off = *on * 0.7f; }
    if (off) vad_off = *off;
    if (vad_off > vad_on) throw Error(SETTING);
}

Model::~Model() = default;
Model::Model(Model &&) noexcept = default;

const std::vector<uint32_t> &Model::output_ids(size_t lang) const { return p_->joiner.out[lang].ids; }
bool Model::has_head() const { return p_->head.has_value(); }

std::optional<Encoded> Model::encode_audio(const Vec &audio, size_t lang) const {
    const size_t t = Fbank::num_frames(audio.size());
    if (t < 16) return std::nullopt;
    const Vec feats = Fbank().frames(audio.data(), audio.size(), 0, 0, t);
    return p_->zip ? p_->zip->full(feats, t, p_->lang_vec[lang]) : p_->zap->encode(feats, t, p_->lang_vec[lang], 0, 0);
}

std::vector<Token> Model::search(const Encoded &e, size_t lang, size_t beam, const ContextGraph *ctx) const {
    if (beam > 1) return p_->dur ? p_->beam_tdt(e.x.data(), e.frames, lang, beam, ctx) : p_->beam_rnnt(e.x.data(), e.frames, lang, beam, ctx);
    Decoding dec = p_->start(lang);
    return p_->greedy(e.x.data(), e.frames, dec, 0);
}

std::optional<float> Model::finished(const Encoded &e, size_t lang) const {
    if (!p_->head || e.frames == 0) return std::nullopt;
    return p_->finished(e, search(e, lang, 1, nullptr));
}

// ---- streaming

Stream::Stream(const Model &m, size_t lang) : m_(m), lang_(lang), embed_cache_(Zipformer::embed_cache_size()), states_(m.p_->zip ? m.p_->zip->states(m.left) : States()), dec_(m.p_->start(lang)) {}

std::vector<Token> Stream::accept(const float *x, size_t n) {
    audio_.insert(audio_.end(), x, x + n);
    const size_t total = audio0_ + audio_.size(), ready = Fbank::num_ready(total);
    if (ready > nfeat_) {
        const Vec f = fb_.frames(audio_.data(), audio_.size(), audio0_, nfeat_, ready);
        feats_.insert(feats_.end(), f.begin(), f.end());
        nfeat_ = ready;
    }
    std::vector<Token> out;
    const size_t step = 2 * m_.chunk, win = step + 13; // 7 frames for the convolutions, 6 for ConvNeXt
    for (; chunks_ * step + win <= nfeat_; chunks_++) {
        const auto t = run_chunk(&feats_[(chunks_ * step - feat0_) * BINS]);
        out.insert(out.end(), t.begin(), t.end());
    }
    // only what the next frames and chunks read stays
    feats_.erase(feats_.begin(), feats_.begin() + static_cast<ptrdiff_t>((chunks_ * step - feat0_) * BINS));
    feat0_ = chunks_ * step;
    const size_t a0 = nfeat_ * 160 > 120 ? nfeat_ * 160 - 120 : 0;
    if (a0 > audio0_) {
        audio_.erase(audio_.begin(), audio_.begin() + static_cast<ptrdiff_t>(a0 - audio0_));
        audio0_ = a0;
    }
    return out;
}

std::vector<Token> Stream::run_chunk(const float *feats) {
    const size_t step = 2 * m_.chunk, win = step + 13;
    if (m_.p_->zap) { // no state in the encoder: it runs again over the left context and the chunk
        const size_t most = (2 * (m_.left + m_.chunk) + 16) * BINS;
        window_.insert(window_.end(), feats + (window_.empty() ? 0 : win - step) * BINS, feats + win * BINS);
        if (window_.size() > most) window_.erase(window_.begin(), window_.end() - static_cast<ptrdiff_t>(most));
        const Encoded all = m_.p_->zap->encode(window_, window_.size() / BINS, m_.p_->lang_vec[lang_], m_.chunk, m_.left);
        const size_t out = std::max<size_t>(m_.chunk / 2, 1), take = std::min(out, all.frames);
        return m_.p_->greedy(&all.x[(all.frames - take) * m_.p_->enc_dim()], take, dec_, static_cast<uint32_t>(chunks_ * out));
    }
    const Encoded e = m_.p_->zip->chunk(feats, win, m_.p_->lang_vec[lang_], embed_cache_, states_, m_.left, processed_);
    processed_ += m_.chunk;
    return m_.p_->greedy(e.x.data(), e.frames, dec_, static_cast<uint32_t>(chunks_ * m_.chunk / 2));
}

} // namespace tinyasrpp
