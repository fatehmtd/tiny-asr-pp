#include "zipformer.h"
#include <cmath>
#include "embed.h"
#include "layers.h"

namespace tinyasrpp {
namespace {

// x * exp(log_scale) / rms(x - bias), per row
struct BiasNorm {
    Vec bias;
    float scale;
    BiasNorm(Tensors &w, const std::string &k, size_t d) : bias(w.vec(k + ".bias", d)), scale(exp_f(w.scalar(k + ".log_scale"))) {}
    void apply(float *x, size_t rows) const {
        const size_t d = bias.size();
        const float inv = 1.0f / static_cast<float>(d);
        for (size_t r = 0; r < rows; r++, x += d) {
            const float s = scale / std::sqrt(loops().sum_diff_sq(x, bias.data(), d) * inv);
            for (size_t c = 0; c < d; c++) x[c] *= s;
        }
    }
};

// Compact relative positional encoding of relative position v.
void rel_pe(float v, size_t dim, float *out) {
    const float cl = std::sqrt(static_cast<float>(dim));
    const float xc = cl * (std::signbit(v) ? -1.0f : 1.0f) * (std::log(std::fabs(v) + cl) - std::log(cl));
    const float ls = static_cast<float>(dim) / (2.0f * 3.14159265358979323846f);
    const float a = std::atan(xc / ls);
    for (size_t f = 0; f < dim / 2; f++) {
        const float b = a * static_cast<float>(f + 1);
        out[2 * f] = std::cos(b);
        out[2 * f + 1] = std::sin(b);
    }
    out[dim - 1] = 1.0f;
}

struct FeedForward {
    Linear in, out;
    FeedForward(Tensors &w, const std::string &k, size_t d) : in(w.linear(k + ".in_proj", true, 0, d)), out(w.linear(k + ".out_proj", true, d, in.n())) {}
    void add_to(Vec &x, size_t t) const {
        add_rows(x, t, 2 * x.size() * in.n(), [&](const float *xb, size_t, size_t r) {
            Vec h = in.apply(xb, r);
            swoosh_l(h);
            return out.apply(h, r);
        });
    }
};

struct AttnWeights {
    size_t heads, qd, pd;
    Linear in, pos;
    AttnWeights(Tensors &w, const std::string &k, size_t d, size_t heads_, size_t qd_, size_t pd_, size_t pos_dim)
        : heads(heads_), qd(qd_), pd(pd_), in(w.linear(k + ".in_proj", true, 2 * heads * qd + heads * pd, d)), pos(w.linear(k + ".linear_pos", false, heads * pd, pos_dim)) {}
    // heads x t x (left + t). masked: key slots to ignore. pe: encodings of relative positions -(left + t - 1) ..= t - 1.
    Vec apply(const Vec &x, size_t t, Vec *keys, size_t left, const std::vector<char> &masked, const Vec &pe) const {
        const Vec y = in.apply(x, t);
        const size_t w = in.n(), qdim = heads * qd, tk = left + t, np = left + 2 * t - 1;
        Vec k(t * qdim);
        for (size_t i = 0; i < t; i++) std::copy_n(&y[i * w + qdim], qdim, &k[i * qdim]);
        k = cat_cache(keys, std::move(k));
        const Vec p = pos.apply(pe, np);
        Vec out(heads * t * tk);
        par::each(heads, heads * t * tk * (qd + pd), [&](size_t hh) {
            Vec qh(t * qd), pt(pd * np);
            for (size_t i = 0; i < t; i++) std::copy_n(&y[i * w + hh * qd], qd, &qh[i * qd]);
            const Vec sc = attn_qk(qh.data(), t, k, tk, qd, qdim, hh * qd);
            float *o = &out[hh * t * tk];
            std::copy(sc.begin(), sc.end(), o);
            // query i and key j are at relative position t - 1 - i + j: with p transposed, each query adds pd runs
            for (size_t n = 0; n < np; n++) for (size_t c = 0; c < pd; c++) pt[c * np + n] = p[(n * heads + hh) * pd + c];
            for (size_t i = 0; i < t; i++) {
                float *row = o + i * tk;
                for (size_t c = 0; c < pd; c++) {
                    const float pq = y[i * w + 2 * qdim + hh * pd + c];
                    const float *v = &pt[c * np + t - 1 - i];
                    for (size_t j = 0; j < tk; j++) row[j] += pq * v[j];
                }
                for (size_t j = 0; j < tk; j++) if (masked[j]) row[j] = -1000.0f;
                loops().softmax(row, tk);
            }
        });
        return out;
    }
};

// Per head, weights (t x tk) times that head's d columns of v (tk rows) -> t x heads * d
Vec weighted(const float *wts, size_t heads, size_t t, size_t tk, const Vec &v, size_t d) {
    Vec out(t * heads * d);
    par::each(heads, heads * t * tk * d, [&](size_t hh) {
        const Vec o = attn_wv(wts + hh * t * tk, t, tk, v, d, v.size() / tk, hh * d);
        for (size_t i = 0; i < t; i++) std::copy_n(&o[i * d], d, &out[(i * heads + hh) * d]);
    });
    return out;
}

struct SelfAttn {
    size_t heads;
    Linear in, out;
    SelfAttn(Tensors &w, const std::string &k, size_t d, size_t heads_) : heads(heads_), in(w.linear(k + ".in_proj", true, 0, d)) {
        if (in.n() % heads != 0) throw Error(SHAPE);
        out = w.linear(k + ".out_proj", true, d, in.n());
    }
    void add_to(Vec &x, size_t t, const Vec &wts, size_t tk, Vec *cache) const {
        const Vec v = cat_cache(cache, in.apply(x, t));
        const size_t k = in.n();
        const Vec o = weighted(wts.data(), heads, t, tk, v, k / heads);
        add_rows(x, t, t * k * out.n(), [&](const float *, size_t r0, size_t r) { return out.apply(&o[r0 * k], r); });
    }
};

// Uses the attention weights of head 0.
struct NonlinAttn {
    size_t hid;
    Linear in, out;
    NonlinAttn(Tensors &w, const std::string &k, size_t d) : hid(3 * d / 4), in(w.linear(k + ".in_proj", true, 3 * hid, d)), out(w.linear(k + ".out_proj", true, d, hid)) {}
    void add_to(Vec &x, size_t t, const Vec &wts, size_t tk, Vec *cache) const {
        const Vec z = in.apply(x, t);
        Vec xs(t * hid);
        for (size_t i = 0; i < t; i++) loops().mul_tanh(&xs[i * hid], &z[(3 * i + 1) * hid], &z[3 * i * hid], hid);
        xs = cat_cache(cache, std::move(xs));
        Vec o = weighted(wts.data(), 1, t, tk, xs, hid);
        for (size_t i = 0; i < t; i++) for (size_t c = 0; c < hid; c++) o[i * hid + c] *= z[(3 * i + 2) * hid + c];
        add_rows(x, t, t * hid * out.n(), [&](const float *, size_t r0, size_t r) { return out.apply(&o[r0 * hid], r); });
    }
};

// Depthwise weights are tap x channel, so that the inner loops run over channels.
struct Conv {
    size_t d, k;
    Linear in, out;
    Vec causal_w, causal_b, chunk_w, chunk_b, scale; // scale: 2 x kernel x channels, for frames near the chunk's edges
    Conv(Tensors &w, const std::string &n, size_t d_, size_t k_) : d(d_), k(k_) {
        const std::string dw = n + ".depthwise_conv.";
        const size_t half = k / 2 + 1;
        in = w.linear(n + ".in_proj", true, 2 * d, d);
        causal_w = transpose(w.vec(dw + "causal_conv.weight", d * half).data(), d, half);
        causal_b = w.vec(dw + "causal_conv.bias", d);
        chunk_w = transpose(w.vec(dw + "chunkwise_conv.weight", d * k).data(), d, k);
        chunk_b = w.vec(dw + "chunkwise_conv.bias", d);
        const Vec sc = w.vec(dw + "chunkwise_conv_scale", 2 * d * k);
        scale = transpose(sc.data(), d, k);
        const Vec r = transpose(&sc[d * k], d, k);
        scale.insert(scale.end(), r.begin(), r.end());
        out = w.linear(n + ".out_proj", true, d, d);
    }
    // cache: the last kernel / 2 rows of gated input before this chunk
    void add_to(Vec &x, size_t t, Vec *cache) const {
        const size_t lp = k / 2;
        Vec g(t * d);
        par::chunks(t, par::block_rows(t, RB), 2 * t * d * d, [&](size_t, size_t r0, size_t r) {
            const Vec z = in.apply(&x[r0 * d], r);
            for (size_t i = 0; i < r; i++) loops().mul_sigmoid(&g[(r0 + i) * d], &z[2 * i * d], &z[(2 * i + 1) * d], d);
        });
        Vec pad = cache ? *cache : Vec(lp * d);
        pad.insert(pad.end(), g.begin(), g.end());
        if (cache) cache->assign(pad.end() - static_cast<ptrdiff_t>(lp * d), pad.end());
        add_rows(x, t, t * d * (lp + 1 + k + d), [&](const float *, size_t r0, size_t rows) {
            Vec yo(rows * d), b(d);
            std::vector<const float *> wp(k + 1), xp(k + 1);
            for (size_t i = r0; i < r0 + rows; i++) {
                float *a = &yo[(i - r0) * d];
                for (size_t u = 0; u <= lp; u++) { wp[u] = causal_w.data() + u * d; xp[u] = pad.data() + (i + u) * d; }
                loops().taps(a, causal_b.data(), wp.data(), xp.data(), lp + 1, d);
                // the chunkwise part: a centred kernel inside this chunk, zero outside, scaled at the edges
                const size_t u0 = lp > i ? lp - i : 0, u1 = std::min(k, t + lp - i);
                for (size_t u = u0; u < u1; u++) { wp[u - u0] = &chunk_w[u * d]; xp[u - u0] = &g[(i + u - lp) * d]; }
                loops().taps(b.data(), chunk_b.data(), wp.data(), xp.data(), u1 - u0, d);
                const float *le = i < k ? &scale[i * d] : nullptr;
                const float *re = i + k >= t ? &scale[(k + i + k - t) * d] : nullptr;
                if (le && re) for (size_t c = 0; c < d; c++) a[c] += b[c] * (1.0f + le[c] + re[c]);
                else if (le || re) for (size_t c = 0; c < d; c++) a[c] += b[c] * (1.0f + (le ? le : re)[c]);
                else add(a, b.data(), d);
            }
            swoosh_r(yo);
            return out.apply(yo, rows);
        });
    }
};

struct Layer {
    AttnWeights attn;
    FeedForward ff1, ff2, ff3;
    NonlinAttn nonlin;
    SelfAttn sa1, sa2;
    Conv conv1, conv2;
    BiasNorm norm;
    Vec bypass_end, bypass_mid;
    Layer(Tensors &w, const std::string &p, size_t d, size_t heads, size_t qd, size_t pd, size_t kernel, size_t pos_dim)
        : attn(w, p + ".self_attn_weights", d, heads, qd, pd, pos_dim), ff1(w, p + ".feed_forward1", d), ff2(w, p + ".feed_forward2", d), ff3(w, p + ".feed_forward3", d),
          nonlin(w, p + ".nonlin_attention", d), sa1(w, p + ".self_attn1", d, heads), sa2(w, p + ".self_attn2", d, heads), conv1(w, p + ".conv_module1", d, kernel),
          conv2(w, p + ".conv_module2", d, kernel), norm(w, p + ".norm", d), bypass_end(w.vec(p + ".bypass.bypass_scale", d)), bypass_mid(w.vec(p + ".bypass_mid.bypass_scale", d)) {}
    void forward(Vec &x, size_t t, LayerState *s, size_t left, const std::vector<char> &masked, const Vec &pe) const {
        const Vec orig = x;
        const size_t tk = left + t;
        const Vec w = attn.apply(x, t, s ? &s->key : nullptr, left, masked, pe);
        ff1.add_to(x, t);
        nonlin.add_to(x, t, w, tk, s ? &s->nonlin : nullptr);
        sa1.add_to(x, t, w, tk, s ? &s->val1 : nullptr);
        conv1.add_to(x, t, s ? &s->conv1 : nullptr);
        ff2.add_to(x, t);
        bypass(orig.data(), x.data(), t, bypass_mid);
        sa2.add_to(x, t, w, tk, s ? &s->val2 : nullptr);
        conv2.add_to(x, t, s ? &s->conv2 : nullptr);
        ff3.add_to(x, t);
        norm.apply(x.data(), t);
        bypass(orig.data(), x.data(), t, bypass_end);
    }
};

Vec softmax_of(const Vec &b) {
    float m = b[0], s = 0;
    for (float v : b) m = std::max(m, v);
    Vec e;
    for (float v : b) { e.push_back(exp_f(v - m)); s += e.back(); }
    for (float &v : e) v /= s;
    return e;
}

// A weighted sum of every w.size() rows (the last row repeated as padding).
Encoded downsample(const Vec &x, size_t t, size_t d, const Vec &w) {
    const size_t ds = w.size(), dt = par::div_ceil(t, ds);
    Encoded r{Vec(dt * d), dt};
    for (size_t i = 0; i < dt; i++)
        for (size_t k = 0; k < ds; k++) {
            const float *v = &x[std::min(i * ds + k, t - 1) * d];
            for (size_t c = 0; c < d; c++) r.x[i * d + c] += w[k] * v[c];
        }
    return r;
}

struct Stack {
    std::vector<Layer> layers;
    size_t dim, ds;
    Vec down, combine;

    void run(Vec &x, size_t t, std::vector<LayerState> *st, size_t left, const std::vector<char> &masked, size_t pos_dim) const {
        const size_t np = left + 2 * t - 1; // the encodings depend on (left, t) alone: once for all layers
        Vec pe(np * pos_dim);
        par::chunks(np, 64, np * pos_dim * 16, [&](size_t, size_t a, size_t n) {
            for (size_t i = a; i < a + n; i++) rel_pe(static_cast<float>(i) - static_cast<float>(left + t - 1), pos_dim, &pe[i * pos_dim]);
        });
        for (size_t l = 0; l < layers.size(); l++) layers[l].forward(x, t, st ? &(*st)[l] : nullptr, left, masked, pe);
    }
    // masked_full: slots of the left context (at 50 Hz) that hold no audio yet
    void forward(Vec &x, size_t t, std::vector<LayerState> *st, size_t left_full, const std::vector<char> &masked_full, size_t pos_dim) const {
        const size_t left = left_full / ds;
        std::vector<char> masked(left);
        for (size_t j = 0; j < left && j * ds < masked_full.size(); j++) masked[j] = masked_full[j * ds];
        if (ds == 1) {
            masked.resize(left + t);
            return run(x, t, st, left, masked, pos_dim);
        }
        Encoded y = downsample(x, t, dim, down);
        masked.resize(left + y.frames);
        run(y.x, y.frames, st, left, masked, pos_dim);
        Vec up(t * dim);
        for (size_t i = 0; i < t; i++) std::copy_n(&y.x[i / ds * dim], dim, &up[i * dim]);
        bypass(x.data(), up.data(), t, combine);
        x = std::move(up);
    }
};

// The front end, with a norm and the language vector on every row.
struct Front {
    Embed embed;
    BiasNorm norm;
    Front(Tensors &w, size_t d0) : embed(w, d0, {"0", "4", "7"}, 8, 32, swoosh_r, swoosh_l), norm(w, "encoder_embed.out_norm", d0) {}
    Vec finish(const Vec &x, size_t t, const Vec &lang) const {
        Vec y = embed.out.apply(x, t);
        norm.apply(y.data(), t);
        for (size_t i = 0; i < t; i++) add(&y[i * lang.size()], lang.data(), lang.size());
        return y;
    }
};
} // namespace

struct Zipformer::Impl {
    std::vector<Stack> stacks;
    size_t pos_dim, dim_out;
    Vec out_down;
    std::optional<Front> front;

    // Stacks and output combination: x (t rows at 50 Hz) -> 25 Hz.
    Encoded encode(Vec x, size_t t, States *states, size_t left, const std::vector<char> &masked) const {
        std::vector<Vec> outs;
        for (size_t s = 0; s < stacks.size(); s++) {
            const size_t cd = x.size() / t, d = stacks[s].dim;
            if (d != cd) { // truncated or zero-padded to this stack's width
                Vec y(t * d);
                for (size_t i = 0; i < t; i++) std::copy_n(&x[i * cd], std::min(d, cd), &y[i * d]);
                x = std::move(y);
            }
            stacks[s].forward(x, t, states ? &(*states)[s] : nullptr, left, masked, pos_dim);
            outs.push_back(x);
        }
        // the last stack's channels, then the extra ones of earlier, wider stacks
        Vec full(t * dim_out);
        size_t have = 0;
        for (size_t s = stacks.size(); s-- > 0;) {
            const size_t d = stacks[s].dim;
            if (d <= have) continue;
            for (size_t i = 0; i < t; i++) std::copy_n(&outs[s][i * d + have], d - have, &full[i * dim_out + have]);
            have = d;
        }
        return downsample(full, t, dim_out, out_down);
    }
};

Zipformer::Zipformer(Tensors &w) : p_(std::make_unique<Impl>()) {
    const size_t ns = w.setting("n_stacks", 1, 16);
    p_->pos_dim = w.setting("pos_dim", 2, 1024);
    p_->dim_out = 0;
    for (size_t s = 0; s < ns; s++) {
        const std::string i = std::to_string(s), base = "encoder.encoders." + i;
        const auto g = [&](const char *k, size_t lo, size_t hi) { return w.setting(std::string(k) + "." + i, lo, hi); };
        const size_t dim = g("encoder_dim", 4, 4096), nl = g("num_encoder_layers", 1, 64), ds = g("downsampling_factor", 1, 64), heads = g("num_heads", 1, 64);
        const size_t qd = g("query_head_dim", 1, 1024), pd = g("pos_head_dim", 1, 1024), kernel = g("cnn_module_kernel", 1, 255);
        Stack st{{}, dim, ds, {}, {}};
        for (size_t l = 0; l < nl; l++) {
            st.layers.emplace_back(w, base + (ds == 1 ? "" : ".encoder") + ".layers." + std::to_string(l), dim, heads, qd, pd, kernel, p_->pos_dim);
            // the streaming state of every layer is laid out as the first one's
            if (st.layers[l].sa1.in.n() != st.layers[0].sa1.in.n() || st.layers[l].sa2.in.n() != st.layers[0].sa2.in.n()) throw Error(SHAPE);
        }
        if (ds != 1) {
            st.down = softmax_of(w.vec(base + ".downsample.bias", ds));
            st.combine = w.vec(base + ".out_combiner.bypass_scale", dim);
        }
        p_->dim_out = std::max(p_->dim_out, dim);
        p_->stacks.push_back(std::move(st));
    }
    p_->out_down = softmax_of(w.vec_in("encoder.downsample_output.bias", 1, 64));
    p_->front.emplace(w, p_->stacks[0].dim);
}

Zipformer::~Zipformer() = default;
size_t Zipformer::dim_in() const { return p_->stacks[0].dim; }
size_t Zipformer::dim_out() const { return p_->dim_out; }
size_t Zipformer::embed_cache_size() { return 3 * Embed::ROW; }

Encoded Zipformer::full(const Vec &feats, size_t t, const Vec &lang) const {
    Vec x = p_->front->embed.convs(feats.data(), t, 3); // with ConvNeXt's 3 rows of zeros on each side
    x = p_->front->embed.convnext(x, t + 6);
    return p_->encode(p_->front->finish(x, t, lang), t, nullptr, 0, {});
}

Encoded Zipformer::chunk(const float *feats, size_t t, const Vec &lang, Vec &embed_cache, States &st, size_t left, size_t processed) const {
    const Vec x = p_->front->embed.convs(feats, t, 0);
    Vec rows = std::move(embed_cache);
    rows.insert(rows.end(), x.begin(), x.end());
    const Vec y = p_->front->embed.convnext(rows, t + 3);
    t -= 3;
    embed_cache.assign(&rows[t * Embed::ROW], &rows[t * Embed::ROW] + 3 * Embed::ROW);
    std::vector<char> masked(left);
    for (size_t j = 0; j < left; j++) masked[j] = j + processed < left;
    return p_->encode(p_->front->finish(y, t, lang), t, &st, left, masked);
}

States Zipformer::states(size_t left_full) const {
    States r;
    for (const Stack &st : p_->stacks) {
        const Layer &l = st.layers[0];
        const size_t left = left_full / st.ds;
        const LayerState s{Vec(left * l.attn.heads * l.attn.qd), Vec(left * l.nonlin.hid), Vec(left * l.sa1.in.n()), Vec(left * l.sa2.in.n()),
                           Vec(l.conv1.k / 2 * st.dim), Vec(l.conv2.k / 2 * st.dim)};
        r.emplace_back(st.layers.size(), s);
    }
    return r;
}

} // namespace tinyasrpp
