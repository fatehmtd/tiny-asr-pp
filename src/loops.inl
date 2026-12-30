// The portable versions of `Loops`: plain loops for the compiler to vectorize. Included by kernels.cpp and once per x86
// level, each time with that file's compiler flags; hence no library templates and everything `static`.
#include "kernels.h"
#include <math.h>
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off) // on by default before Visual Studio 2022
#endif

namespace tinyasrpp {
namespace {

#ifndef TINYASRPP_OWN_ROWS
template <size_t R> static inline void kernel(const float *a, size_t k, const float *panel, const float *init, float *out, size_t stride, size_t cols) {
    float acc[R][16];
    for (size_t r = 0; r < R; r++) for (size_t l = 0; l < 16; l++) acc[r][l] = init[l];
    for (size_t p = 0; p < k; p++) {
        const float *b = panel + p * 16;
        for (size_t r = 0; r < R; r++) {
            const float x = a[r * k + p];
            for (size_t l = 0; l < 16; l++) acc[r][l] += x * b[l];
        }
    }
    for (size_t r = 0; r < R; r++) for (size_t l = 0; l < cols; l++) out[r * stride + l] = acc[r][l];
}

static void rows(const float *a, size_t m, size_t k, const float *panel, const float *init, float *out, size_t stride, size_t cols) {
    size_t i = 0;
    for (; i + 6 <= m; i += 6) kernel<6>(a + i * k, k, panel, init, out + i * stride, stride, cols);
    for (; i < m; i++) kernel<1>(a + i * k, k, panel, init, out + i * stride, stride, cols);
}

template <size_t R> static inline void kernel_q8(const float *a, size_t k, const int8_t *panel, const float *scale, const float *init, float *out, size_t stride) {
    float acc[R][16] = {};
    for (size_t p = 0; p < k; p++) {
        float b[16];
        for (size_t l = 0; l < 16; l++) b[l] = static_cast<float>(panel[p * 16 + l]);
        for (size_t r = 0; r < R; r++) {
            const float x = a[r * k + p];
            for (size_t l = 0; l < 16; l++) acc[r][l] += x * b[l];
        }
    }
    for (size_t r = 0; r < R; r++) for (size_t l = 0; l < 16; l++) out[r * stride + l] = init[l] + acc[r][l] * scale[l];
}

static void rows_q8(const float *a, size_t m, size_t k, const int8_t *panel, const float *scale, const float *init, size_t panels, float *out, size_t stride) {
    for (size_t jp = 0; jp < panels; jp++, panel += k * 16, scale += 16, init += 16, out += 16) {
        size_t i = 0;
        for (; i + 4 <= m; i += 4) kernel_q8<4>(a + i * k, k, panel, scale, init, out + i * stride, stride);
        for (; i < m; i++) kernel_q8<1>(a + i * k, k, panel, scale, init, out + i * stride, stride);
    }
}
#endif

static void swoosh(float *x, size_t n, float shift, float c) {
    for (size_t i = 0; i < n; i++) x[i] = softplus(x[i] - shift) - 0.08f * x[i] - c;
}
static void swash(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = 0.25f * softplus(4.0f * x[i] - 1.0f) - 0.08f * x[i] - 0.07831542f;
}
static void silu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] *= sigmoid(x[i]);
}
static void sigmoid_all(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = sigmoid(x[i]);
}
static void mul_sigmoid(float *o, const float *a, const float *g, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = a[i] * sigmoid(g[i]);
}
static void mul_tanh(float *o, const float *a, const float *g, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = a[i] * tanh_f(g[i]);
}
static void tanh_add(float *o, const float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = tanh_f(a[i] + b[i]);
}
static void exp_sub(float *o, const float *x, float m, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = exp_f(x[i] - m);
}
static void lstm(const float *g, float *c, float *h, size_t n) {
    for (size_t j = 0; j < n; j++) {
        const float i = sigmoid(g[j]), f = sigmoid(g[n + j]), gg = tanh_f(g[2 * n + j]), o = sigmoid(g[3 * n + j]);
        c[j] = f * c[j] + i * gg;
        h[j] = o * tanh_f(c[j]);
    }
}

// Sums in 8 lanes, as upstream has them: the order decides the last bits.
static float sum8(const float *s) {
    float t = 0.0f;
    for (size_t l = 0; l < 8; l++) t += s[l];
    return t;
}
static void softmax(float *x, size_t n) {
    float max = -3.40282347e+38f;
    for (size_t i = 0; i < n; i++) max = x[i] > max ? x[i] : max;
    exp_sub(x, x, max, n);
    float s[8] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) for (size_t l = 0; l < 8; l++) s[l] += x[i + l];
    for (size_t l = 0; i < n; i++, l++) s[l] += x[i];
    const float inv = 1.0f / sum8(s);
    for (size_t j = 0; j < n; j++) x[j] *= inv;
}
static void gelu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = gelu_f(x[i]);
}
// Summed in order, as upstream does it.
static void layer_norm(float *x, size_t d, const float *w, const float *b) {
    const float inv_d = 1.0f / static_cast<float>(d);
    float mean = 0.0f, var = 0.0f;
    for (size_t i = 0; i < d; i++) mean += x[i];
    mean *= inv_d;
    for (size_t i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    const float inv = 1.0f / sqrtf(var * inv_d + 1e-5f);
    for (size_t i = 0; i < d; i++) x[i] = (x[i] - mean) * inv * w[i] + b[i];
}
static float sum_sq(const float *x, size_t n) {
    float s[8] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) for (size_t l = 0; l < 8; l++) s[l] += x[i + l] * x[i + l];
    for (size_t l = 0; i < n; i++, l++) s[l] += x[i] * x[i];
    return sum8(s);
}
static float sum_diff_sq(const float *x, const float *b, size_t n) {
    float s[8] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) for (size_t l = 0; l < 8; l++) { const float d = x[i + l] - b[i + l]; s[l] += d * d; }
    for (size_t l = 0; i < n; i++, l++) { const float d = x[i] - b[i]; s[l] += d * d; }
    return sum8(s);
}

// B channels held in registers across all taps.
template <size_t B> static inline void tap_block(float *o, const float *init, const float *const *w, const float *const *x, size_t taps, size_t c0) {
    float acc[B];
    for (size_t l = 0; l < B; l++) acc[l] = init[c0 + l];
    for (size_t t = 0; t < taps; t++) {
        const float *wt = w[t] + c0, *xt = x[t] + c0;
        for (size_t l = 0; l < B; l++) acc[l] += wt[l] * xt[l];
    }
    for (size_t l = 0; l < B; l++) o[c0 + l] = acc[l];
}
static void taps(float *o, const float *init, const float *const *w, const float *const *x, size_t taps, size_t n) {
    size_t c = 0;
    for (; c + 64 <= n; c += 64) tap_block<64>(o, init, w, x, taps, c);
    for (; c + 16 <= n; c += 16) tap_block<16>(o, init, w, x, taps, c);
    for (; c < n; c++) tap_block<1>(o, init, w, x, taps, c);
}

static void dec_conv(const float *w, const float *x, size_t d, size_t k1, float *o) {
    for (size_t g = 0; g < d / 4; g++) {
        float acc[4] = {};
        for (size_t k = 0; k < k1; k++)
            for (size_t i = 0; i < 4; i++)
                for (size_t l = 0; l < 4; l++) acc[l] += w[(g * k1 + k) * 16 + i * 4 + l] * x[k * d + g * 4 + i];
        for (size_t l = 0; l < 4; l++) o[g * 4 + l] = acc[l] > 0.0f ? acc[l] : 0.0f;
    }
}

static float absmax(const float *x, size_t n) {
    float m[16] = {};
    for (size_t i = 0; i < n; i += 16) // n is a multiple of 16
        for (size_t l = 0; l < 16; l++) { const float v = fabsf(x[i + l]); m[l] = v > m[l] ? v : m[l]; }
    float r = 0;
    for (size_t l = 0; l < 16; l++) r = m[l] > r ? m[l] : r;
    return r;
}

// Rounded half away from zero; NaN is 0 and what does not fit is clamped (only broken audio gets there).
static void quant8(const float *x, size_t n, float inv, int8_t *q, size_t stride) {
    for (size_t i = 0; i < n; i += 8, q += stride)
        for (size_t l = 0; l < 8; l++) {
            const float r = x[i + l] * inv, y = r + (r >= 0.0f ? 0.5f : -0.5f);
            q[l] = static_cast<int8_t>(static_cast<int32_t>(y >= 127.0f ? 127.0f : y <= -128.0f ? -128.0f : y == y ? y : 0.0f));
        }
}

static Loops all_loops() {
    return {rows, rows_q8, swoosh, swash, silu, sigmoid_all, mul_sigmoid, mul_tanh, tanh_add, exp_sub, lstm, softmax, gelu, layer_norm, sum_sq, sum_diff_sq, taps, dec_conv, absmax, quant8, nullptr};
}

} // namespace
} // namespace tinyasrpp
