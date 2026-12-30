#include "zapformer.h"
#include <cmath>
#include "embed.h"
#include "layers.h"

namespace tinyasrpp {
namespace {
constexpr size_t FREQS = 64;

void swash(Vec &x) { loops().swash(x.data(), x.size()); }
void silu(Vec &x) { loops().silu(x.data(), x.size()); }

float finite(Tensors &w, const std::string &k) {
    const float v = w.scalar(k);
    if (!std::isfinite(v)) throw Error(SHAPE);
    return v;
}

struct RmsNorm {
    float scale, eps2;
    RmsNorm(Tensors &w, const std::string &k) : scale(finite(w, k + ".scale")) {
        const float eps = finite(w, k + ".eps");
        eps2 = std::max(eps * eps, 1e-12f);
    }
    void apply(Vec &x, size_t d) const {
        const float inv = 1.0f / static_cast<float>(d);
        for (size_t i = 0; i < x.size(); i += d) {
            const float m = scale / std::sqrt(loops().sum_sq(&x[i], d) * inv + eps2);
            for (size_t c = 0; c < d; c++) x[i + c] *= m;
        }
    }
};

// Scales by the running mean square of the rows so far, which starts from a learned ballast.
struct CausalNorm {
    float scale, offset, frames, sum;
    CausalNorm(Tensors &w, const std::string &k) : scale(finite(w, k + ".scale")), offset(finite(w, k + ".offset")) {
        const float rms = finite(w, k + ".ballast_rms");
        frames = 100.0f * std::fabs(finite(w, k + ".ballast_frames"));
        sum = frames * rms * rms;
    }
    void apply(Vec &x, size_t d) const {
        const float inv = 1.0f / static_cast<float>(d);
        float run = sum;
        for (size_t t = 0; t * d < x.size(); t++) {
            float *row = &x[t * d];
            run += loops().sum_sq(row, d) * inv;
            const float len = frames + static_cast<float>(t + 1), m = scale * std::sqrt(len / std::max(run, 1e-12f)) + offset;
            for (size_t c = 0; c < d; c++) row[c] *= m;
        }
    }
};

// Triangular angular-frequency basis of the relative positions -(t - 1)..=t - 1: (2 t - 1) x 2 FREQS, real then
// imaginary parts.
Vec basis_of(size_t t) {
    const double low = 0.001, lo = std::log(low), hi = std::log(1.0 + low);
    double fr[FREQS] = {}, wl[FREQS], wr[FREQS], sf[FREQS];
    for (size_t k = 1; k < FREQS; k++) fr[k] = 3.14159265358979323846 * (std::pow(2.71828182845904523536, lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(FREQS - 1)) - low);
    for (size_t k = 0; k < FREQS; k++) {
        wl[k] = k == 0 ? fr[1] - fr[0] : fr[k] - fr[k - 1];
        wr[k] = k + 1 == FREQS ? fr[k] - fr[k - 1] : fr[k + 1] - fr[k];
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }
    Vec b((2 * t - 1) * 2 * FREQS);
    std::fill_n(&b[(t - 1) * 2 * FREQS], FREQS, 1.0f);
    for (size_t d = 1; d < t; d++) {
        const double dt = static_cast<double>(d), t2 = dt * dt;
        float *pos = &b[(t - 1 + d) * 2 * FREQS], *neg = &b[(t - 1 - d) * 2 * FREQS];
        for (size_t k = 0; k < FREQS; k++) {
            const double a = fr[k] * dt, r = (fr[k] - wr[k]) * dt, l = (fr[k] + wl[k]) * dt, inv = 1.0 / sf[k];
            const auto re = static_cast<float>(((std::cos(a) - std::cos(r)) / (wr[k] * t2) + (std::cos(a) - std::cos(l)) / (wl[k] * t2)) * inv);
            const auto im = static_cast<float>(((std::sin(a) - std::sin(r)) / (wr[k] * t2) + (std::sin(a) - std::sin(l)) / (wl[k] * t2)) * inv);
            pos[k] = neg[k] = re;
            pos[FREQS + k] = im;
            neg[FREQS + k] = -im;
        }
    }
    return b;
}

// Columns [from, from + n) of rows of `width`.
Vec columns(const Vec &x, size_t t, size_t width, size_t from, size_t n) {
    Vec y(t * n);
    for (size_t i = 0; i < t; i++) std::copy_n(&x[i * width + from], n, &y[i * n]);
    return y;
}

struct Ffn {
    Linear in, out;
    Ffn(Tensors &w, const std::string &p, size_t d) : in(w.linear(p + ".in_proj", true, 0, d)), out(w.linear(p + ".out_proj", true, d, in.n())) {}
    Vec forward(const Vec &x, size_t t) const {
        Vec h = in.apply(x, t);
        silu(h);
        return out.apply(h, t);
    }
};

struct ConvModule {
    size_t d, k;
    Linear in, out;
    Vec dw, mean; // dw: kernel x channels
    ConvModule(Tensors &w, const std::string &p, size_t d_, size_t k_)
        : d(d_), k(k_), in(w.linear(p + ".in_proj", true, 2 * d, d)), out(w.linear(p + ".out_proj", true, d, d)),
          dw(transpose(w.vec(p + ".depthwise_conv.weight", d * k).data(), d, k)), mean(w.vec(p + ".weighted_mean.weights", d)) {}
    Vec forward(Vec x, size_t t) const {
        for (float &v : x) v *= 3.0f;
        const Vec xy = in.apply(x, t);
        x = columns(xy, t, 2 * d, 0, d);
        Vec gate = columns(xy, t, 2 * d, d, d), h(t * d), sum(d);
        const Vec zero(d);
        loops().sigmoid(gate.data(), gate.size());
        std::vector<const float *> wp(k), xp(k);
        for (size_t i = 0; i < t; i++) { // a causal depthwise convolution and the mean of the rows so far
            add(sum.data(), &x[i * d], d);
            const float inv = 1.0f / static_cast<float>(i + 1);
            const size_t j0 = k - 1 > i ? k - 1 - i : 0;
            for (size_t j = j0; j < k; j++) { wp[j - j0] = &dw[j * d]; xp[j - j0] = &x[(i + j + 1 - k) * d]; }
            float *o = &h[i * d];
            loops().taps(o, zero.data(), wp.data(), xp.data(), k - j0, d);
            for (size_t c = 0; c < d; c++) o[c] = (o[c] + sum[c] * inv * mean[c]) * gate[i * d + c];
        }
        silu(h);
        return out.apply(h, t);
    }
};

// Which rows a chunk may look at: 0 chunk: all.
struct Reach { size_t chunk, left_chunks; };

struct Attn {
    size_t heads, qd, pd, vd;
    RmsNorm norm;
    Linear qkp, vg, out;
    Vec rel, mean; // rel: (heads * pd) x 2 FREQS
    Attn(Tensors &w, const std::string &p, size_t d, size_t h, size_t q, size_t pos, size_t v)
        : heads(h), qd(q), pd(pos), vd(v), norm(w, p + ".in_norm"), qkp(w.linear(p + ".qkp_in_proj", true, h * (2 * q + pos), d)), vg(w.linear(p + ".vg_in_proj", true, 3 * h * v, d)),
          out(w.linear(p + ".out_proj", true, d, h * v)), rel(w.vec(p + ".rel_pos.weight", h * pos * 2 * FREQS)), mean(w.vec(p + ".weighted_mean.weights", h * v)) {}

    Vec forward(Vec x_qkp, const Vec &x_vg, size_t t, const Packed &basis, Reach reach) const {
        const size_t width = qkp.n(), vdim = heads * vd, lags = 2 * t - 1;
        norm.apply(x_qkp, x_qkp.size() / t);
        const Vec z = qkp.apply(x_qkp, t);
        const Vec pos_w = gemm(rel.data(), heads * pd, basis, nullptr); // (heads * pd) x lags

        const Vec all = vg.apply(x_vg, t);
        Vec v = columns(all, t, 3 * vdim, 0, vdim), gi = columns(all, t, 3 * vdim, vdim, vdim), go = columns(all, t, 3 * vdim, 2 * vdim, vdim);
        loops().sigmoid(gi.data(), gi.size());
        loops().sigmoid(go.data(), go.size());
        for (size_t i = 0; i < v.size(); i++) v[i] *= gi[i];
        Vec wm(t * vdim), sum(vdim); // the weighted mean of the rows so far
        for (size_t i = 0; i < t; i++) {
            const float inv = 1.0f / static_cast<float>(i + 1);
            for (size_t c = 0; c < vdim; c++) {
                sum[c] += v[i * vdim + c];
                wm[i * vdim + c] = sum[c] * inv * mean[c];
            }
        }

        const float ks = 1.0f / std::sqrt(static_cast<float>(qd));
        Vec o(t * vdim);
        par::each(heads, heads * t * t * (qd + vd), [&](size_t h) {
            Vec q = columns(z, t, width, h * qd, qd);
            for (float &x : q) x *= ks;
            const Vec p = columns(z, t, width, 2 * heads * qd + h * pd, pd);
            Vec s = attn_qk(q.data(), t, z, t, qd, width, (heads + h) * qd);
            const Vec ps = gemm(p.data(), t, Packed::from_cols(&pos_w[h * pd * lags], pd, lags, lags), nullptr);
            for (size_t i = 0; i < t; i++) {
                float *row = &s[i * t];
                const float *rel_row = &ps[i * lags + (t - 1 - i)];
                const size_t c = reach.chunk ? i / reach.chunk : 0;
                const size_t lo = c > reach.left_chunks ? (c - reach.left_chunks) * reach.chunk : 0, hi = reach.chunk ? std::min((c + 1) * reach.chunk, t) : t;
                for (size_t j = 0; j < t; j++) row[j] = j < lo || j >= hi ? -1000.0f : row[j] + rel_row[j];
                loops().softmax(row, t);
            }
            const Vec oh = attn_wv(s.data(), t, t, v, vd, vdim, h * vd);
            for (size_t i = 0; i < t; i++) std::copy_n(&oh[i * vd], vd, &o[i * vdim + h * vd]);
        });
        for (size_t i = 0; i < o.size(); i++) o[i] = (o[i] + wm[i]) * go[i];
        return out.apply(o, t);
    }
};

struct Layer {
    Ffn ff1;
    Attn attn;
    std::optional<ConvModule> conv;
    std::optional<Ffn> ff2; // with conv
    CausalNorm norm;
    void forward(Vec &x, size_t t, size_t d, const Packed &basis, Reach reach) const {
        const Vec orig = x;
        const auto plus = [&](const Vec &y) { add(x.data(), y.data(), x.size()); };
        plus(ff1.forward(x, t));
        plus(attn.forward(orig, x, t, basis, reach));
        if (conv) {
            plus(conv->forward(x, t));
            plus(ff2->forward(x, t));
        }
        for (size_t i = 0; i < x.size(); i++) x[i] = orig[i] + 0.25f * (x[i] - orig[i]);
        norm.apply(x, d);
        for (float &v : x) v = v < -5.0f ? -5.0f : v > 5.0f ? 5.0f : v;
    }
};

struct Stack {
    size_t ds, dim;
    Linear down, up; // the same weights: ds rows <-> one of `dim`
    float input_scale;
    Vec residual; // one per layer, and the input's first
    std::vector<Layer> layers;
    void forward(Vec &x, size_t t_full, size_t chunk, size_t left_chunks) const {
        const size_t t = t_full / ds; // ds rows of x read as one
        Vec y = down.apply(x, t), sum(t * dim);
        for (size_t i = 0; i < y.size(); i++) { sum[i] = residual[0] * y[i]; y[i] *= input_scale; }
        const Packed basis = Packed::from_rows(basis_of(t).data(), 2 * t - 1, 2 * FREQS, 2 * FREQS);
        for (size_t l = 0; l < layers.size(); l++) {
            layers[l].forward(y, t, dim, basis, {chunk / ds, left_chunks});
            for (size_t i = 0; i < y.size(); i++) sum[i] += residual[l + 1] * y[i];
        }
        add(x.data(), up.apply(sum, t).data(), x.size());
    }
};
} // namespace

struct Zapformer::Impl {
    size_t d0, ds_out, ds_max = 1;
    std::vector<Stack> stacks;
    RmsNorm norm;
    Embed embed;
    explicit Impl(Tensors &w)
        : d0(w.setting("encoder_dim.0", 4, 4096)), ds_out(w.cfg.count("output_downsampling_factor") ? w.setting("output_downsampling_factor", 1, 16) : 2), norm(w, "encoder.out_norm"),
          embed(w, d0, {"0", "3", "5"}, 16, 64, swash, swash) {}
};

Zapformer::Zapformer(Tensors &w) {
    const size_t ns = w.setting("n_stacks", 1, 16);
    p_ = std::make_unique<Impl>(w);
    for (size_t s = 0; s < ns; s++) {
        const std::string i = std::to_string(s), base = "encoder.encoders." + i;
        const auto g = [&](const char *k, size_t lo, size_t hi) { return w.setting(std::string(k) + "." + i, lo, hi); };
        const size_t dim = g("encoder_dim", 4, 4096), nl = g("num_encoder_layers", 1, 64), ds = g("downsampling_factor", 1, 64), heads = g("num_heads", 1, 64);
        const size_t qd = g("query_head_dim", 1, 1024), vd = g("value_head_dim", 1, 1024), pd = g("pos_head_dim", 1, 1024), kernel = g("cnn_module_kernel", 0, 255);
        const size_t full = p_->d0 * ds;
        p_->ds_max = std::max(p_->ds_max, ds);
        Stack st{ds, dim, {}, {}, finite(w, base + ".input_scale"), w.vec(base + ".residual_scales", nl + 1), {}};
        const Tensor t = w.take(base + ".proj.weight");
        if (t.rows() != dim || t.cols() != full) throw Error(SHAPE);
        const Vec f = t.floats();
        st.down = w.pack(t);
        st.up.f = Packed::from_cols(f.data(), dim, full, full);
        for (size_t l = 0; l < nl; l++) {
            const std::string p = base + ".layers." + std::to_string(l);
            Layer y{Ffn(w, p + ".feed_forward1", dim), Attn(w, p + ".self_attn", dim, heads, qd, pd, vd), {}, {}, CausalNorm(w, p + ".norm")};
            if (kernel > 0) {
                y.conv.emplace(w, p + ".conv_module", dim, kernel);
                y.ff2.emplace(w, p + ".feed_forward2", dim);
            }
            st.layers.push_back(std::move(y));
        }
        p_->stacks.push_back(std::move(st));
    }
    if (p_->ds_max % p_->ds_out != 0) throw Error(SHAPE);
    // every stack reads whole groups of its `ds` rows
    for (const Stack &st : p_->stacks) if (p_->ds_max % st.ds != 0) throw Error(SHAPE);
}

Zapformer::~Zapformer() = default;
size_t Zapformer::dim_in() const { return p_->d0; }
size_t Zapformer::dim_out() const { return p_->d0 * p_->ds_out; }

Encoded Zapformer::encode(const Vec &feats, size_t t, const Vec &lang, size_t chunk, size_t left) const {
    const size_t d0 = p_->d0;
    if (t < 9) return {}; // not one frame
    Vec x = p_->embed.convs(feats.data(), t, 3);
    x = p_->embed.out.apply(p_->embed.convnext(x, t + 6), t);
    for (float &v : x) v *= 0.15f;
    for (size_t i = 0; i < t; i++) add(&x[i * d0], lang.data(), d0);
    // whole groups of rows for every stack: the last row repeated
    const size_t full = par::div_ceil(t, p_->ds_max) * p_->ds_max;
    x.resize(full * d0);
    for (size_t i = t; i < full; i++) std::copy_n(&x[(t - 1) * d0], d0, &x[i * d0]);
    for (const Stack &st : p_->stacks) st.forward(x, full, chunk, chunk ? left / chunk : 0);
    Encoded e{std::move(x), par::div_ceil(t, p_->ds_out)};
    e.x.resize(e.frames * dim_out());
    p_->norm.apply(e.x, dim_out());
    return e;
}

} // namespace tinyasrpp
