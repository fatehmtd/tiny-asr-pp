// The NEON versions of `Loops` and the integer product for ARMv8.0. Multiplications and additions are fused where
// upstream fuses them, so the last bits differ from the portable loops.
#include "kernels.h"
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#include <cmath>

namespace tinyasrpp {
namespace {

constexpr float LOG2E = 1.44269504088896340736f;

// R rows times one panel; the same sums whatever R is.
template <size_t R> void kernel(const float *a, size_t k, const float *panel, const float *init, float *out, size_t stride) {
    float32x4_t acc[R][4];
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < 4; j++) acc[r][j] = vld1q_f32(init + 4 * j);
    size_t p = 0;
    for (; p + 4 <= k; p += 4) { // one load of each row's 4 values, used by lane
        float32x4_t x[R];
        for (size_t r = 0; r < R; r++) x[r] = vld1q_f32(a + r * k + p);
#define STEP(L) { \
        const float *b = panel + (p + L) * NR; \
        const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12); \
        for (size_t r = 0; r < R; r++) { \
            acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, x[r], L); \
            acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, x[r], L); \
            acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, x[r], L); \
            acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, x[r], L); \
        } }
        STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
    }
    for (; p < k; p++)
        for (size_t r = 0; r < R; r++)
            for (size_t j = 0; j < 4; j++) acc[r][j] = vfmaq_f32(acc[r][j], vld1q_f32(panel + p * NR + 4 * j), vdupq_n_f32(a[r * k + p]));
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < 4; j++) vst1q_f32(out + r * stride + 4 * j, acc[r][j]);
}

void rows(const float *a, size_t m, size_t k, const float *panel, const float *init, float *out, size_t stride, size_t cols) {
    float part[5 * NR];
    for (size_t i = 0; i < m;) {
        const size_t r = m - i < 5 ? m - i : 5;
        float *o = cols == NR ? out + i * stride : part;
        const size_t st = cols == NR ? stride : NR;
        const float *x = a + i * k;
        switch (r) {
            case 5: kernel<5>(x, k, panel, init, o, st); break;
            case 4: kernel<4>(x, k, panel, init, o, st); break;
            case 3: kernel<3>(x, k, panel, init, o, st); break;
            case 2: kernel<2>(x, k, panel, init, o, st); break;
            default: kernel<1>(x, k, panel, init, o, st);
        }
        if (cols != NR) for (size_t h = 0; h < r; h++) for (size_t l = 0; l < cols; l++) out[(i + h) * stride + l] = part[h * NR + l];
        i += r;
    }
}

template <size_t R> void kernel_q8(const float *a, size_t k, const int8_t *panel, const float *scale, const float *init, float *out, size_t stride) {
    float32x4_t acc[R][4];
    for (auto &row : acc) for (float32x4_t &v : row) v = vdupq_n_f32(0);
    for (size_t p = 0; p < k; p++) {
        const int8x16_t q = vld1q_s8(panel + p * NR);
        const int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
        const float32x4_t b[4] = {vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))),
                                  vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))};
        for (size_t r = 0; r < R; r++) {
            const float32x4_t x = vdupq_n_f32(a[r * k + p]);
            for (size_t j = 0; j < 4; j++) acc[r][j] = vfmaq_f32(acc[r][j], b[j], x);
        }
    }
    for (size_t r = 0; r < R; r++)
        for (size_t j = 0; j < 4; j++) vst1q_f32(out + r * stride + 4 * j, vfmaq_f32(vld1q_f32(init + 4 * j), acc[r][j], vld1q_f32(scale + 4 * j)));
}

void rows_q8(const float *a, size_t m, size_t k, const int8_t *panel, const float *scale, const float *init, size_t panels, float *out, size_t stride) {
    for (size_t jp = 0; jp < panels; jp++, panel += k * NR, scale += NR, init += NR, out += NR) {
        size_t i = 0;
        for (; i + 4 <= m; i += 4) kernel_q8<4>(a + i * k, k, panel, scale, init, out + i * stride, stride);
        for (; i < m; i++) kernel_q8<1>(a + i * k, k, panel, scale, init, out + i * stride, stride);
    }
}

// 2^t for t >= -126, with the polynomial of `exp_f`.
inline float32x4_t pow2(float32x4_t t) {
    t = vmaxq_f32(t, vdupq_n_f32(-126.0f));
    const float32x4_t i = vrndmq_f32(t), f = vsubq_f32(t, i);
    float32x4_t p = vdupq_n_f32(0.001333355f);
    for (float c : {0.009618129f, 0.05550411f, 0.2402265f, 0.6931472f, 1.0f}) p = vfmaq_f32(vdupq_n_f32(c), p, f);
    return vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(i), vdupq_n_s32(127)), 23)), p);
}

// a * softplus(b * x - shift) - 0.08 x - c. Whole blocks of 16 in vectors, the rest as `softplus` does it: a different
// polynomial, so the split matters.
inline void affine(float *x, size_t n, float a, float b, float shift, float c) {
    const size_t n16 = n / 16 * 16;
    for (size_t i = 0; i < n16; i += 4) {
        const float32x4_t v = vld1q_f32(x + i), y = vfmaq_n_f32(vdupq_n_f32(-shift), v, b);
        const float32x4_t e = pow2(vmulq_f32(vabsq_f32(y), vdupq_n_f32(-LOG2E)));
        float32x4_t q = vdupq_n_f32(-0.0064526126f); // ln(1 + e) / e
        for (float k : {0.03608452f, -0.09532249f, 0.16764785f, -0.24073076f, 0.33179826f, -0.49987406f, 0.9999964f}) q = vfmaq_f32(vdupq_n_f32(k), q, e);
        const float32x4_t sp = vfmaq_f32(vmaxq_f32(y, vdupq_n_f32(0)), e, q);
        vst1q_f32(x + i, vfmsq_f32(vfmaq_n_f32(vdupq_n_f32(-c), sp, a), vdupq_n_f32(0.08f), v));
    }
    for (size_t i = n16; i < n; i++) x[i] = a * softplus(b * x[i] - shift) - 0.08f * x[i] - c;
}
void swoosh(float *x, size_t n, float shift, float c) { affine(x, n, 1.0f, 1.0f, shift, c); }
void swash(float *x, size_t n) { affine(x, n, 0.25f, 4.0f, 1.0f, 0.07831542f); }

// sigmoid(x), or x times that
template <bool MUL> void logistic(float *x, size_t n) {
    const size_t n16 = n / 16 * 16;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (size_t i = 0; i < n16; i += 4) {
        const float32x4_t v = vld1q_f32(x + i), e = pow2(vminq_f32(vmulq_f32(v, vdupq_n_f32(-LOG2E)), vdupq_n_f32(126.0f)));
        vst1q_f32(x + i, vdivq_f32(MUL ? v : one, vaddq_f32(one, e)));
    }
    for (size_t i = n16; i < n; i++) x[i] = MUL ? x[i] * sigmoid(x[i]) : sigmoid(x[i]);
}

float sum(const float32x4_t s[4]) { return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))); }

void softmax(float *x, size_t n) {
    const size_t n16 = n / 16 * 16;
    float max = -3.40282347e+38f;
    for (size_t i = 0; i < n; i++) max = x[i] > max ? x[i] : max;
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (size_t i = 0; i < n16; i += 16)
        for (size_t j = 0; j < 4; j++) {
            const float32x4_t e = pow2(vmulq_f32(vsubq_f32(vld1q_f32(x + i + 4 * j), vdupq_n_f32(max)), vdupq_n_f32(LOG2E)));
            vst1q_f32(x + i + 4 * j, e);
            s[j] = vaddq_f32(s[j], e);
        }
    float t = sum(s);
    for (size_t i = n16; i < n; i++) t += x[i] = exp_f(x[i] - max);
    const float inv = 1.0f / t;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void gelu(float *x, size_t n) {
    const size_t n16 = n / 16 * 16;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (size_t i = 0; i < n16; i += 4) {
        const float32x4_t v = vld1q_f32(x + i), z = vmulq_f32(v, vdupq_n_f32(0.707106781186547524401f));
        const float32x4_t t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.3275911f), vabsq_f32(z)));
        const float32x4_t e = pow2(vmulq_f32(vmulq_f32(z, z), vdupq_n_f32(-LOG2E)));
        float32x4_t q = vdupq_n_f32(1.0614054f);
        for (float c : {-1.453152f, 1.4214137f, -0.28449674f, 0.2548296f}) q = vfmaq_f32(vdupq_n_f32(c), q, t);
        const uint32x4_t erf = vreinterpretq_u32_f32(vfmsq_f32(one, vmulq_f32(t, q), e));
        const float32x4_t s = vreinterpretq_f32_u32(veorq_u32(erf, vandq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(0x80000000u))));
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), v), vaddq_f32(one, s)));
    }
    for (size_t i = n16; i < n; i++) x[i] = gelu_f(x[i]);
}

void layer_norm(float *x, size_t d, const float *w, const float *b) {
    const size_t d16 = d / 16 * 16;
    const float inv_d = 1.0f / static_cast<float>(d);
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (size_t i = 0; i < d16; i += 16) for (size_t j = 0; j < 4; j++) s[j] = vaddq_f32(s[j], vld1q_f32(x + i + 4 * j));
    float t = sum(s);
    for (size_t i = d16; i < d; i++) t += x[i];
    const float mean = t * inv_d;
    const float32x4_t m = vdupq_n_f32(mean);
    for (float32x4_t &v : s) v = vdupq_n_f32(0);
    for (size_t i = 0; i < d16; i += 16)
        for (size_t j = 0; j < 4; j++) {
            const float32x4_t v = vsubq_f32(vld1q_f32(x + i + 4 * j), m);
            s[j] = vfmaq_f32(s[j], v, v);
        }
    float var = sum(s);
    for (size_t i = d16; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    const float inv = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    for (size_t i = 0; i < d16; i += 4)
        vst1q_f32(x + i, vfmaq_f32(vld1q_f32(b + i), vmulq_f32(vsubq_f32(vld1q_f32(x + i), m), vdupq_n_f32(inv)), vld1q_f32(w + i)));
    for (size_t i = d16; i < d; i++) x[i] = (x[i] - mean) * inv * w[i] + b[i];
}

float sum_sq(const float *x, size_t n) {
    const size_t n16 = n / 16 * 16;
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (size_t i = 0; i < n16; i += 16)
        for (size_t j = 0; j < 4; j++) {
            const float32x4_t v = vld1q_f32(x + i + 4 * j);
            s[j] = vfmaq_f32(s[j], v, v);
        }
    float t = sum(s);
    for (size_t i = n16; i < n; i++) t += x[i] * x[i];
    return t;
}

float sum_diff_sq(const float *x, const float *b, size_t n) {
    const size_t n16 = n / 16 * 16;
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (size_t i = 0; i < n16; i += 16)
        for (size_t j = 0; j < 4; j++) {
            const float32x4_t d = vsubq_f32(vld1q_f32(x + i + 4 * j), vld1q_f32(b + i + 4 * j));
            s[j] = vfmaq_f32(s[j], d, d);
        }
    float t = sum(s);
    for (size_t i = n16; i < n; i++) t += (x[i] - b[i]) * (x[i] - b[i]);
    return t;
}

void dec_conv(const float *w, const float *x, size_t d, size_t k1, float *o) {
    for (size_t g = 0; g < d / 4; g++) {
        float32x4_t acc = vdupq_n_f32(0);
        for (size_t t = 0; t < k1; t++) {
            const float *wt = w + (g * k1 + t) * 16;
            const float32x4_t v = vld1q_f32(x + t * d + g * 4);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wt), v, 0);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wt + 4), v, 1);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wt + 8), v, 2);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wt + 12), v, 3);
        }
        vst1q_f32(o + g * 4, vmaxq_f32(acc, vdupq_n_f32(0)));
    }
}

float absmax(const float *x, size_t n) {
    float32x4_t m[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (size_t i = 0; i < n; i += 16) for (size_t j = 0; j < 4; j++) m[j] = vmaxnmq_f32(m[j], vabsq_f32(vld1q_f32(x + i + 4 * j)));
    return vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3])));
}

inline int8x8_t narrow(int32x4_t a, int32x4_t b) { return vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))); }

void quant8(const float *x, size_t n, float inv, int8_t *q, size_t stride) {
    for (size_t i = 0; i < n; i += 8, q += stride)
        vst1_s8(q, narrow(vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), inv)), vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), inv))));
}

void quant16(const float *x, size_t n, float inv, int8_t *hi, int8_t *lo, size_t stride) {
    const int32x4_t lim = vdupq_n_s32(127);
    for (size_t i = 0; i < n; i += 8, hi += stride, lo += stride) {
        int32x4_t h[2], l[2];
        for (size_t j = 0; j < 2; j++) {
            const float32x4_t v = vmulq_n_f32(vld1q_f32(x + i + 4 * j), inv);
            h[j] = vcvtaq_s32_f32(vmulq_n_f32(v, 1.0f / 255.0f));
            l[j] = vcvtaq_s32_f32(vfmsq_f32(v, vcvtq_f32_s32(h[j]), vdupq_n_f32(255.0f)));
            l[j] = vmaxq_s32(vminq_s32(l[j], lim), vnegq_s32(lim));
        }
        vst1_s8(hi, narrow(h[0], h[1]));
        vst1_s8(lo, narrow(l[0], l[1]));
    }
}

// Two times 8 steps of one 2 x 2 block; |a| <= 127 and |w| <= 128, so two products fit in 16 bits.
inline void mac2(int32x4_t acc[4], int8x16_t a0, int8x16_t w0, int8x16_t a1, int8x16_t w1) {
    const int8x8_t al = vget_low_s8(a0), ah = vget_high_s8(a0), wl = vget_low_s8(w0), wh = vget_high_s8(w0);
    const int8x8_t bl = vget_low_s8(a1), bh = vget_high_s8(a1), vl = vget_low_s8(w1), vh = vget_high_s8(w1);
    acc[0] = vpadalq_s16(acc[0], vmlal_s8(vmull_s8(al, wl), bl, vl));
    acc[1] = vpadalq_s16(acc[1], vmlal_s8(vmull_s8(al, wh), bl, vh));
    acc[2] = vpadalq_s16(acc[2], vmlal_s8(vmull_s8(ah, wl), bh, vl));
    acc[3] = vpadalq_s16(acc[3], vmlal_s8(vmull_s8(ah, wh), bh, vh));
}

// RP pairs of rows times one panel, half a panel (two pairs of outputs) at a time to stay within the registers.
template <size_t RP, bool INT4>
void tile(const int8_t *q, const float *sa, const int8_t *w, const float *sw, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    const size_t ng = k / g;
    for (size_t half = 0; half < 2; half++) {
        float32x4_t f[RP][2];
        for (auto &row : f) for (float32x4_t &v : row) v = vdupq_n_f32(0);
        for (size_t c = 0; c < ng; c++) {
            int32x4_t acc[RP][2][4];
            for (auto &r : acc) for (auto &p : r) for (int32x4_t &v : p) v = vdupq_n_s32(0);
            for (size_t kk = c * g; kk < (c + 1) * g; kk += 16)
                for (size_t r = 0; r < RP; r++) {
                    const int8_t *x = q + r * 2 * k + kk * 2;
                    const int8x16_t a0 = vld1q_s8(x), a1 = vld1q_s8(x + 16);
                    for (size_t p = 0; p < 2; p++) {
                        const int8_t *wp = w + kk * (INT4 ? 4 : 8) + 32 * half + 16 * p;
                        const int8x16_t v = vld1q_s8(wp);
                        if constexpr (INT4) mac2(acc[r][p], a0, vshlq_n_s8(v, 4), a1, vandq_s8(v, vdupq_n_s8(-16)));
                        else mac2(acc[r][p], a0, v, a1, vld1q_s8(wp + 64));
                    }
                }
            for (size_t r = 0; r < RP; r++) {
                const float32x4_t s = vcombine_f32(vdup_n_f32(sa[2 * r * ng + c]), vdup_n_f32(sa[(2 * r + 1) * ng + c]));
                for (size_t p = 0; p < 2; p++) {
                    const int32x4_t *v = acc[r][p];
                    const int32x4_t d = vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]));
                    const float32x2_t ws = vld1_f32(sw + c * 8 + 4 * half + 2 * p);
                    f[r][p] = vfmaq_f32(f[r][p], vcvtq_f32_s32(d), vmulq_f32(s, vcombine_f32(ws, ws)));
                }
            }
        }
        const float32x4_t b = vld1q_f32(bias + 4 * half);
        for (size_t r = 0; r < RP; r++) {
            float *o = out + 2 * r * stride + 4 * half;
            vst1q_f32(o, vaddq_f32(vcombine_f32(vget_low_f32(f[r][0]), vget_low_f32(f[r][1])), b));
            vst1q_f32(o + stride, vaddq_f32(vcombine_f32(vget_high_f32(f[r][0]), vget_high_f32(f[r][1])), b));
        }
    }
}

template <bool INT4>
void product(const int8_t *q, const float *sa, const int32_t *, size_t rows, const uint8_t *w, const float *sw, size_t panels, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1);
    for (size_t jp = 0; jp < panels; jp++) {
        const auto *wp = reinterpret_cast<const int8_t *>(w + jp * pb);
        for (size_t r = 0; r < rows;) {
            const bool two = rows - r >= 4;
            (two ? tile<2, INT4> : tile<1, INT4>)(q + r * k, sa + r * ng, wp, sw + jp * ng * 8, k, g, bias + jp * 8, out + r * stride + jp * 8, stride);
            r += two ? 4 : 2;
        }
    }
}
} // namespace

void use_neon(Loops &l) {
    l.rows = rows;
    l.rows_q8 = rows_q8;
    l.swoosh = swoosh;
    l.swash = swash;
    l.silu = logistic<true>;
    l.sigmoid = logistic<false>;
    l.softmax = softmax;
    l.gelu = gelu;
    l.layer_norm = layer_norm;
    l.sum_sq = sum_sq;
    l.sum_diff_sq = sum_diff_sq;
    l.dec_conv = dec_conv;
    l.absmax = absmax;
    l.quant8 = quant8;
    l.quant16 = quant16;
}
Products products_neon() { return {product<false>, product<true>}; }

} // namespace tinyasrpp
#endif
