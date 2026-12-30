#include "lid.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include "layers.h"
#include "unicode.h"

namespace tinyasrpp {
namespace {
constexpr double PI = 3.14159265358979323846;
constexpr size_t RATE = 16000, N_FFT = 400, HOP = 160, N_BINS = N_FFT / 2 + 1;
constexpr size_t MOST = 30 * RATE, MAX_POS = MOST / HOP / 2; // encoder frames of 20 ms

// ---- the file: "TLID", version 1, sizes, languages, tensors in a fixed order

[[noreturn]] void bad() { throw Error("language model: corrupted, or not a tinylid v1 file"); }

struct Reader {
    const uint8_t *p;
    size_t left;
    const uint8_t *take(size_t n) {
        if (n > left) bad();
        left -= n;
        p += n;
        return p - n;
    }
    size_t u8() { return *take(1); }
    size_t u32() { return le(take(4), 4); }
    Vec floats(size_t n) {
        if (n > left / 4) bad();
        const uint8_t *b = take(4 * n);
        Vec v(n);
        for (size_t i = 0; i < n; i++) v[i] = float_of(le(b + 4 * i, 4));
        return v;
    }
    // f32, or int4 with a 16-bit float scale per `group` values, which stays int4 if groups do not cross rows.
    // rows * cols < 2^30 for every size the header may give.
    Tensor tensor(size_t rows, size_t cols) {
        const size_t kind = u8(), n = rows * cols;
        if (u32() != rows || u32() != cols || kind > 1) bad();
        Tensor t;
        t.dims = {rows, cols};
        if (kind == 0) { t.f = floats(n); return t; }
        const size_t group = u32();
        if (group == 0 || n % group != 0 || n % 2 != 0) bad();
        const uint8_t *s = take(n / group * 2), *q = take(n / 2);
        Vec scales(n / group);
        for (size_t i = 0; i < scales.size(); i++) scales[i] = half(le(s + 2 * i, 2));
        if (cols % group != 0) {
            t.f.resize(n);
            for (size_t i = 0; i < n; i++) t.f[i] = static_cast<float>((i % 2 ? q[i / 2] >> 4 : q[i / 2] & 15) - 8) * scales[i / group];
            return t;
        }
        t.bits = 4;
        t.group = group;
        t.row = cols;
        t.raw.assign(q, q + n / 2);
        t.scales = std::move(scales);
        return t;
    }
    Vec vec(size_t n) { return tensor(n, 1).floats(); }
    Linear linear(size_t rows, size_t cols) {
        Linear l = Tensors::pack(tensor(rows, cols));
        l.b = vec(rows);
        return l;
    }
    // Queries (times `scale`), keys (without a bias) and values as one layer of 3 d outputs.
    Linear qkv(size_t d, float scale) {
        Tensor q = tensor(d, d);
        const Vec q_b = vec(d);
        const Tensor k = tensor(d, d), v = tensor(d, d);
        const Vec v_b = vec(d);
        for (float &x : q.bits ? q.scales : q.f) x *= scale;
        Tensor all;
        all.dims = {3 * d, d};
        const bool int4 = q.bits && k.bits && v.bits && q.group == k.group && q.group == v.group;
        if (int4) { all.bits = 4; all.group = q.group; all.row = d; }
        for (const Tensor *t : std::initializer_list<const Tensor *>{&q, &k, &v}) {
            const Vec part = int4 ? t->scales : t->floats();
            Vec &to = int4 ? all.scales : all.f;
            to.insert(to.end(), part.begin(), part.end());
            if (int4) all.raw.insert(all.raw.end(), t->raw.begin(), t->raw.end());
        }
        Linear l = Tensors::pack(all);
        l.b.resize(3 * d);
        for (size_t i = 0; i < d; i++) { l.b[i] = q_b[i] * scale; l.b[2 * d + i] = v_b[i]; }
        return l;
    }
};

// ---- Whisper's spectrogram: a 400-point Hann window and FFT, as 16 x 25 with 25 = 5 x 5

struct Cx { float re, im; };
Cx operator*(Cx a, Cx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
Cx operator+(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
Cx operator-(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }

void fft5(Cx *x) {
    constexpr float C1 = 0.309017f, S1 = 0.9510565f, C2 = -0.809017f, S2 = 0.58778524f; // cos and sin of 2 pi / 5, 4 pi / 5
    const Cx x0 = x[0], t1 = x[1] + x[4], t2 = x[2] + x[3], t3 = x[1] - x[4], t4 = x[2] - x[3];
    x[0] = x0 + t1 + t2;
    const Cx m1{x0.re + C1 * t1.re + C2 * t2.re, x0.im + C1 * t1.im + C2 * t2.im}, m2{x0.re + C2 * t1.re + C1 * t2.re, x0.im + C2 * t1.im + C1 * t2.im};
    const Cx s1{S1 * t3.im + S2 * t4.im, -(S1 * t3.re + S2 * t4.re)}, s2{S2 * t3.im - S1 * t4.im, -(S2 * t3.re - S1 * t4.re)};
    x[1] = m1 + s1;
    x[4] = m1 - s1;
    x[2] = m2 + s2;
    x[3] = m2 - s2;
}

struct Fft400 {
    std::array<float, N_FFT> hann;
    std::array<Cx, 8> tw16;
    std::array<Cx, 25> tw25;
    std::array<Cx, N_FFT> tw400;
    Fft400() {
        for (size_t i = 0; i < N_FFT; i++) hann[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * PI * static_cast<double>(i) / static_cast<double>(N_FFT)));
        const auto fill = [](auto &tw, double n) {
            for (size_t k = 0; k < tw.size(); k++) {
                const double a = -2.0 * PI * static_cast<double>(k) / n;
                tw[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
            }
        };
        fill(tw16, 16.0);
        fill(tw25, 25.0);
        fill(tw400, 400.0);
    }
    void power(const float *x, float *out) const {
        constexpr size_t REV[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        Cx g[16][25];
        for (size_t n2 = 0; n2 < 25; n2++) { // 25 FFTs of 16 points
            Cx r[16];
            for (size_t n1 = 0; n1 < 16; n1++) r[REV[n1]] = {x[25 * n1 + n2] * hann[25 * n1 + n2], 0.0f};
            for (size_t s = 0; s < 16; s += 2) {
                const Cx a = r[s], b = r[s + 1];
                r[s] = {a.re + b.re, 0.0f};
                r[s + 1] = {a.re - b.re, 0.0f};
            }
            for (size_t len = 4; len <= 16; len *= 2)
                for (size_t s = 0; s < 16; s += len)
                    for (size_t k = 0; k < len / 2; k++) {
                        Cx &a = r[s + k], &b = r[s + k + len / 2];
                        const Cx t = b * tw16[k * (16 / len)];
                        b = a - t;
                        a = a + t;
                    }
            for (size_t k1 = 0; k1 < 16; k1++) g[k1][n2] = r[k1] * tw400[k1 * n2 % N_FFT];
        }
        for (size_t k1 = 0; k1 < 16; k1++) { // 16 FFTs of 5 x 5 points
            Cx t[5][5];
            for (size_t m2 = 0; m2 < 5; m2++) {
                Cx c[5];
                for (size_t m1 = 0; m1 < 5; m1++) c[m1] = g[k1][5 * m1 + m2];
                fft5(c);
                for (size_t q1 = 0; q1 < 5; q1++) t[q1][m2] = c[q1] * tw25[q1 * m2 % 25];
            }
            for (size_t q1 = 0; q1 < 5; q1++) {
                fft5(t[q1]);
                for (size_t q2 = 0; q2 < 5; q2++) {
                    const size_t k = 16 * (5 * q2 + q1) + k1;
                    if (k < N_BINS) out[k] = t[q1][q2].re * t[q1][q2].re + t[q1][q2].im * t[q1][q2].im;
                }
            }
        }
    }
};

// The rows a convolution of 3 taps reads (padding 1): per output frame, [channel][tap].
Vec taps3(const Vec &x, size_t frames, size_t ch, size_t out_frames, size_t stride) {
    Vec col(out_frames * ch * 3);
    for (size_t t = 0; t < out_frames; t++)
        for (size_t j = 0; j < 3; j++) {
            const size_t src = t * stride + j; // one more than the frame
            if (src < 1 || src > frames) continue;
            for (size_t i = 0; i < ch; i++) col[(t * ch + i) * 3 + j] = x[(src - 1) * ch + i];
        }
    return col;
}

// In 8 lanes, as upstream has it: the order decides the last bits.
float dot(const float *a, const float *b, size_t n) {
    float acc[8] = {}, s = 0, rest = 0;
    const size_t n8 = n / 8 * 8;
    for (size_t i = 0; i < n8; i += 8) for (size_t l = 0; l < 8; l++) acc[l] += a[i + l] * b[i + l];
    for (const float v : acc) s += v;
    for (size_t i = n8; i < n; i++) rest += a[i] * b[i];
    return s + rest;
}

template <class N> void normalize(Vec &x, const N &n) {
    for (size_t i = 0; i < x.size(); i += n.w.size()) loops().layer_norm(&x[i], n.w.size(), n.w.data(), n.b.data());
}

// The names recognizer models have for these languages.
std::string_view renamed(std::string_view c) { return c == "ckb" ? "ku-Sorani" : c == "kmr" ? "ku-Kurmanji" : c; }

// `allowed` names `lang`: the same code, a variant of it ("uz-Cyrl" for "uz"), or the plain code of one ("ku" for "ku-Sorani").
bool allows(std::string_view allowed, std::string_view lang) {
    const auto base = base_code(allowed);
    return same_code(allowed, lang) || same_code(base, lang) || (base.size() == allowed.size() && same_code(allowed, base_code(lang)));
}
} // namespace

LanguageId::LanguageId(const uint8_t *data, size_t len) {
    Reader r{data, len};
    if (std::memcmp(r.take(4), "TLID", 4) != 0 || r.u32() != 1) bad();
    mels_ = r.u32(), d_ = r.u32(), heads_ = r.u32();
    const size_t n_layers = r.u32(), n_langs = r.u32(), d = d_;
    if (mels_ < 1 || mels_ > 1024 || d < 4 || d > 8192 || d % 2 != 0 || heads_ == 0 || d % heads_ != 0 || n_layers > 64 || n_langs < 1 || n_langs > 4096) bad();
    std::vector<size_t> ffn(n_layers);
    for (size_t &f : ffn) if ((f = r.u32()) < 1 || f > 65536) bad();
    std::vector<Codes> names;
    for (size_t i = 0; i < n_langs; i++) { // "uk", or with its close languages "uk\0ru,be"
        const size_t n = r.u8();
        std::string_view s(reinterpret_cast<const char *>(r.take(n)), n);
        if (!valid_utf8(s)) bad();
        const size_t end = std::min(s.find('\0'), s.size());
        langs.emplace_back(renamed(s.substr(0, end)));
        names.emplace_back();
        for (s.remove_prefix(std::min(end + 1, s.size())); !s.empty();) {
            const size_t comma = std::min(s.find(','), s.size());
            if (comma) names.back().push_back(renamed(s.substr(0, comma)));
            s.remove_prefix(std::min(comma + 1, s.size()));
        }
    }
    close_ = close_languages(langs, names);
    mel_filters_ = Packed::from_rows(r.floats(mels_ * N_BINS).data(), mels_, N_BINS, N_BINS);
    conv1_ = r.linear(d, mels_ * 3);
    conv2_ = r.linear(d, d * 3);
    const auto norm = [&] { Norm n; n.w = r.vec(d); n.b = r.vec(d); return n; };
    for (const size_t f : ffn) {
        Layer l;
        l.ln1 = norm();
        l.qkv = r.qkv(d, 1.0f / std::sqrt(static_cast<float>(d / heads_)));
        l.o = r.linear(d, d);
        l.ln2 = norm();
        l.fc1 = r.linear(f, d);
        l.fc2 = r.linear(d, f);
        layers_.push_back(std::move(l));
    }
    ln_out_ = norm();
    pool_ = r.tensor(1, d).floats();
    pool_bias_ = r.vec(1)[0];
    norm_ = norm();
    head_ = r.linear(n_langs, d);
    if (r.left != 0) bad();

    pos_.resize(MAX_POS * d); // Whisper's fixed positions: sines, then cosines
    const size_t half = d / 2;
    const double inc = std::log(10000.0) / static_cast<double>(half - 1);
    for (size_t t = 0; t < MAX_POS; t++)
        for (size_t i = 0; i < half; i++) {
            const double a = static_cast<double>(t) * std::exp(-inc * static_cast<double>(i));
            pos_[t * d + i] = static_cast<float>(std::sin(a));
            pos_[t * d + half + i] = static_cast<float>(std::cos(a));
        }
}

Vec LanguageId::predict(const float *x, size_t n, uint32_t rate, bool exact) const {
    const par::Pass pass(exec.get());
    if (rate != RATE) { // what 30 s of output read, and some more
        const Vec r = resample(x, static_cast<size_t>(std::min<uint64_t>(n, uint64_t{30} * rate + 1024)), rate);
        return predict(r.data(), r.size(), RATE, exact);
    }
    n = std::min(n, MOST);
    constexpr size_t FRAME = 2 * HOP;
    Vec padded(exact ? MOST : std::max<size_t>(par::div_ceil(n, FRAME), 1) * FRAME);
    std::copy_n(x, n, padded.data());
    return classify(log_mel(padded), padded.size() / HOP, std::max<size_t>(n / FRAME, 1));
}

std::optional<std::pair<std::string, float>> LanguageId::detect(const float *x, size_t n, const Codes &candidates) const {
    if (n == 0) return std::nullopt;
    return pick(langs, close_, predict(x, n, RATE, false), candidates);
}

// frames x mels; frame i is centred on sample 160 i, samples outside the audio are mirrored
Vec LanguageId::log_mel(const Vec &x) const {
    const size_t frames = x.size() / HOP;
    const auto last = static_cast<ptrdiff_t>(x.size()) - 1;
    const Fft400 fft;
    Vec power(frames * N_BINS);
    par::chunks(frames, 64, frames * 8000, [&](size_t, size_t t0, size_t count) {
        float win[N_FFT];
        for (size_t t = t0; t < t0 + count; t++) {
            for (size_t k = 0; k < N_FFT; k++) {
                ptrdiff_t i = std::abs(static_cast<ptrdiff_t>(t * HOP + k) - static_cast<ptrdiff_t>(N_FFT / 2));
                if (i > last) i = std::max<ptrdiff_t>(2 * last - i, 0);
                win[k] = x[static_cast<size_t>(i)];
            }
            fft.power(win, &power[t * N_BINS]);
        }
    });
    Vec mel = gemm(power.data(), frames, mel_filters_, nullptr);
    float max = -3.40282347e+38f;
    for (float &v : mel) {
        v = ln_f(v > 1e-10f ? v : 1e-10f) * 0.434294481903251827651f;
        max = v > max ? v : max;
    }
    for (float &v : mel) v = (std::max(v, max - 8.0f) + 4.0f) / 4.0f;
    return mel;
}

// heard: the encoder frames with real audio, the only ones that are pooled
Vec LanguageId::classify(const Vec &mel, size_t frames, size_t heard) const {
    const size_t t = frames / 2, d = d_;
    Vec h = conv1_.apply(taps3(mel, frames, mels_, frames, 1), frames);
    loops().gelu(h.data(), h.size());
    Vec x = conv2_.apply(taps3(h, frames, d, t, 2), t);
    loops().gelu(x.data(), x.size());
    add(x.data(), pos_.data(), x.size());
    for (size_t i = 0; i < layers_.size(); i++) x = layer(x, t, i + 1 == layers_.size() ? heard : t, layers_[i]);
    x.resize(heard * d);
    normalize(x, ln_out_);
    Vec score(heard), pooled(d);
    for (size_t i = 0; i < heard; i++) score[i] = dot(&x[i * d], pool_.data(), d) + pool_bias_;
    loops().softmax(score.data(), heard);
    for (size_t i = 0; i < heard; i++) for (size_t c = 0; c < d; c++) pooled[c] += score[i] * x[i * d + c];
    normalize(pooled, norm_);
    Vec probs = head_.apply(pooled, 1);
    loops().softmax(probs.data(), probs.size());
    return probs;
}

// A transformer layer over x (t frames); only the first `rows` frames of its output.
Vec LanguageId::layer(const Vec &x, size_t t, size_t rows, const Layer &l) const {
    const size_t d = d_, dh = d / heads_;
    Vec h = x;
    normalize(h, l.ln1);
    const Vec qkv = l.qkv.apply(h, t);
    Vec ctx(rows * d);
    par::each(heads_, 2 * rows * t * d, [&](size_t head) {
        const size_t c0 = head * dh;
        Vec q(rows * dh);
        for (size_t i = 0; i < rows; i++) std::copy_n(&qkv[i * 3 * d + c0], dh, &q[i * dh]);
        Vec att = attn_qk(q.data(), rows, qkv, t, dh, 3 * d, d + c0);
        for (size_t i = 0; i < rows; i++) loops().softmax(&att[i * t], t);
        const Vec out = attn_wv(att.data(), rows, t, qkv, dh, 3 * d, 2 * d + c0);
        for (size_t i = 0; i < rows; i++) std::copy_n(&out[i * dh], dh, &ctx[i * d + c0]);
    });
    Vec y(x.begin(), x.begin() + static_cast<ptrdiff_t>(rows * d));
    add(y.data(), l.o.apply(ctx, rows).data(), y.size());
    h = y;
    normalize(h, l.ln2);
    Vec f = l.fc1.apply(h, rows);
    loops().gelu(f.data(), f.size());
    add(y.data(), l.fc2.apply(f, rows).data(), y.size());
    return y;
}

// A windowed sinc (Hann, 16 zero crossings) with the weights worked out once per phase.
Vec resample(const float *x, size_t n, uint32_t rate) {
    const uint32_t g = std::gcd(rate, static_cast<uint32_t>(RATE));
    const size_t up = RATE / g, down = rate / g;
    const double cutoff = std::min(static_cast<double>(RATE) / static_cast<double>(rate), 1.0);
    const auto side = static_cast<size_t>(std::ceil(16.0 / cutoff));
    const size_t taps = 2 * side; // up <= 16000: 4096 phases are close enough
    const size_t phases = std::min<size_t>(up, 4096);
    Vec table(phases * taps);
    std::vector<double> w(taps);
    for (size_t p = 0; p < phases; p++) {
        double sum = 0;
        for (size_t j = 0; j < taps; j++) {
            const double dist = (static_cast<double>(j) - static_cast<double>(side) + 1.0) - static_cast<double>(p) / static_cast<double>(phases), a = dist * cutoff;
            const double sinc = std::fabs(a) < 1e-9 ? 1.0 : std::sin(PI * a) / (PI * a);
            w[j] = sinc * std::max(0.5 + 0.5 * std::cos(PI * dist / static_cast<double>(side)), 0.0);
            sum += w[j];
        }
        for (size_t j = 0; j < taps; j++) table[p * taps + j] = static_cast<float>(w[j] / sum);
    }
    Vec out(static_cast<size_t>(static_cast<uint64_t>(n) * up / down));
    for (size_t o = 0; o < out.size(); o++) {
        const uint64_t at = static_cast<uint64_t>(o) * down; // in 1/up input samples
        const float *row = &table[static_cast<size_t>(at % up) * phases / up * taps];
        const auto start = static_cast<ptrdiff_t>(at / up) - static_cast<ptrdiff_t>(side) + 1, len = static_cast<ptrdiff_t>(n);
        if (start >= 0 && start + static_cast<ptrdiff_t>(taps) <= len) { out[o] = dot(x + start, row, taps); continue; }
        float acc = 0, sum = 0; // at the ends only the taps inside the audio
        for (size_t j = 0; j < taps; j++) {
            const ptrdiff_t i = start + static_cast<ptrdiff_t>(j);
            if (i >= 0 && i < len) { acc += row[j] * x[i]; sum += row[j]; }
        }
        out[o] = std::fabs(sum) > 1e-9f ? acc / sum : 0.0f;
    }
    return out;
}

LanguageId::Close LanguageId::close_languages(const std::vector<std::string> &langs, const std::vector<Codes> &names) {
    Close out(langs.size());
    const auto add = [&](size_t i, const Codes &codes) {
        for (const auto c : codes)
            for (size_t j = 0; j < langs.size(); j++) if (same_code(langs[j], c)) { if (j != i) out[i].push_back(j); break; }
    };
    if (std::any_of(names.begin(), names.end(), [](const Codes &n) { return !n.empty(); })) {
        for (size_t i = 0; i < names.size(); i++) add(i, names[i]);
        return out;
    }
    // files from before they carried the groups
    for (const Codes &g : {Codes{"uk", "ru", "be"}, {"id", "ms"}, {"bs", "hr", "sr"}, {"cs", "sk"}, {"da", "no", "nb", "nn"}, {"hi", "ur", "mr"}, {"bg", "mk"}, {"zh", "yue"}, {"th", "lo"}})
        for (size_t i = 0; i < langs.size(); i++)
            if (std::any_of(g.begin(), g.end(), [&](std::string_view c) { return same_code(c, langs[i]); })) add(i, g);
    return out;
}

Vec LanguageId::limit(const std::vector<std::string> &langs, const Close &close, const Vec &probs, const Codes &allowed) {
    std::vector<bool> ok;
    for (const auto &l : langs) ok.push_back(std::any_of(allowed.begin(), allowed.end(), [&](std::string_view a) { return allows(a, l); }));
    if (std::find(ok.begin(), ok.end(), true) == ok.end()) return probs;
    const auto other = static_cast<size_t>(std::find(langs.begin(), langs.end(), "other") - langs.begin());
    Vec out(probs.size());
    for (size_t i = 0; i < langs.size(); i++) {
        size_t to = i;
        if (!ok[i] && i != other) {
            to = other;
            bool found = false;
            for (const size_t j : close[i]) if (ok[j] && (!found || !(probs[j] < probs[to]))) { to = j; found = true; }
        }
        if (to < out.size()) out[to] += probs[i];
    }
    float sum = 0;
    for (const float v : out) sum += v;
    if (sum > 0) for (float &v : out) v /= sum;
    return out;
}

std::optional<std::pair<std::string, float>> LanguageId::pick(const std::vector<std::string> &langs, const Close &close, const Vec &probs, const Codes &candidates) {
    const Vec p = limit(langs, close, probs, candidates);
    // The code to answer with; empty: not a candidate. Variants of a language sound the same: the first one listed.
    const auto code = [&](const std::string &l) -> std::string_view {
        if (candidates.empty()) return l == "other" || l == "nospeech" ? std::string_view() : l;
        const auto c = std::find_if(candidates.begin(), candidates.end(), [&](std::string_view a) { return allows(a, l); });
        return c == candidates.end() ? std::string_view() : c->size() >= l.size() ? *c : l; // the more exact of the two
    };
    std::optional<size_t> best;
    for (size_t i = 0; i < langs.size(); i++) if (!code(langs[i]).empty() && (!best || !(p[i] < p[*best]))) best = i;
    if (!best) return std::nullopt;
    return std::pair(std::string(code(langs[*best])), p[*best]);
}

} // namespace tinyasrpp
