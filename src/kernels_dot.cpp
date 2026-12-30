// The integer product with `sdot` (ARMv8.2 dotprod). Built with that extension on: nothing here may be shared with code
// that runs on older CPUs.
#include "kernels.h"
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

namespace tinyasrpp {
namespace {

// 4 steps of k (lane L of every row's activations) for the 8 outputs of panel P.
template <size_t P, int L, size_t R, size_t V> inline void step(int32x4_t (&acc)[R][V], int8x16_t w0, int8x16_t w1, const int8x16_t (&a)[R]) {
    for (size_t r = 0; r < R; r++) {
        acc[r][2 * P] = vdotq_laneq_s32(acc[r][2 * P], w0, a[r], L);
        acc[r][2 * P + 1] = vdotq_laneq_s32(acc[r][2 * P + 1], w1, a[r], L);
    }
}

// 16 steps of k for panel P. int4: per 8 steps, the low nibbles are the first 4, the high ones the next.
template <size_t P, bool INT4, size_t R, size_t V> inline void steps(int32x4_t (&acc)[R][V], const int8_t *w, const int8x16_t (&a)[R]) {
    if constexpr (INT4) {
        const int8x16_t mask = vdupq_n_s8(-16);
        const int8x16_t v0 = vld1q_s8(w), v1 = vld1q_s8(w + 16);
        step<P, 0>(acc, vshlq_n_s8(v0, 4), vshlq_n_s8(v1, 4), a);
        step<P, 1>(acc, vandq_s8(v0, mask), vandq_s8(v1, mask), a);
        const int8x16_t v2 = vld1q_s8(w + 32), v3 = vld1q_s8(w + 48);
        step<P, 2>(acc, vshlq_n_s8(v2, 4), vshlq_n_s8(v3, 4), a);
        step<P, 3>(acc, vandq_s8(v2, mask), vandq_s8(v3, mask), a);
    } else {
        step<P, 0>(acc, vld1q_s8(w), vld1q_s8(w + 16), a);
        step<P, 1>(acc, vld1q_s8(w + 32), vld1q_s8(w + 48), a);
        step<P, 2>(acc, vld1q_s8(w + 64), vld1q_s8(w + 80), a);
        step<P, 3>(acc, vld1q_s8(w + 96), vld1q_s8(w + 112), a);
    }
}

// R rows times P panels (two for few rows, to use every activation load twice). The sums are the same for any R and P.
template <size_t R, size_t P, bool INT4>
void tile(const int8_t *q, const float *sa, const int8_t *w, const float *sw, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1), sb = INT4 ? 64 : 128;
    float32x4_t f[R][2 * P];
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < 2 * P; j++) f[r][j] = vdupq_n_f32(0);
    for (size_t c = 0, st = 0; c < ng; c++) {
        int32x4_t acc[R][2 * P];
        for (size_t r = 0; r < R; r++) for (size_t j = 0; j < 2 * P; j++) acc[r][j] = vdupq_n_s32(0);
        for (const size_t end = st + g / 16; st < end; st++) {
            int8x16_t a[R];
            for (size_t r = 0; r < R; r++) a[r] = vld1q_s8(q + r * k + st * 16);
            steps<0, INT4>(acc, w + st * sb, a);
            if constexpr (P == 2) steps<1, INT4>(acc, w + pb + st * sb, a);
        }
        for (size_t j = 0; j < 2 * P; j++) {
            const float32x4_t s = vld1q_f32(sw + (j / 2 * ng + c) * 8 + j % 2 * 4);
            for (size_t r = 0; r < R; r++) f[r][j] = vfmaq_f32(f[r][j], vcvtq_f32_s32(acc[r][j]), vmulq_n_f32(s, sa[r * ng + c]));
        }
    }
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < 2 * P; j++) vst1q_f32(out + r * stride + 4 * j, vaddq_f32(f[r][j], vld1q_f32(bias + 4 * j)));
}

template <bool INT4>
void product(const int8_t *q, const float *sa, const int32_t *, size_t rows, const uint8_t *w, const float *sw, size_t panels, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1);
    const auto *wp = reinterpret_cast<const int8_t *>(w);
    size_t jp = 0;
    if (rows <= 2)
        for (; jp + 2 <= panels; jp += 2)
            (rows == 2 ? tile<2, 2, INT4> : tile<1, 2, INT4>)(q, sa, wp + jp * pb, sw + jp * ng * 8, k, g, bias + jp * 8, out + jp * 8, stride);
    for (; jp < panels; jp++)
        for (size_t r = 0; r < rows;) {
            const size_t left = rows - r, n = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
            (n == 8 ? tile<8, 1, INT4> : n == 4 ? tile<4, 1, INT4> : n == 2 ? tile<2, 1, INT4> : tile<1, 1, INT4>)
                (q + r * k, sa + r * ng, wp + jp * pb, sw + jp * ng * 8, k, g, bias + jp * 8, out + r * stride + jp * 8, stride);
            r += n;
        }
}
} // namespace

Products products_dot() { return {product<false>, product<true>}; }

} // namespace tinyasrpp
#endif
