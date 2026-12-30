// The integer product with `smmla` (ARMv8.6 i8mm): one instruction per 2 rows x 2 outputs x 8 steps of k. Built with that
// extension on: nothing here may be shared with code that runs on older CPUs.
#include "kernels.h"
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

namespace tinyasrpp {
namespace {

// RP pairs of rows times P panels (two for few rows). The sums are the same for any RP and P.
template <size_t RP, size_t P, bool INT4>
void tile(const int8_t *q, const float *sa, const int8_t *w, const float *sw, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    constexpr size_t V = 4 * P; // pairs of outputs
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1), per = INT4 ? 16 : 8;
    float32x4_t f[RP][V];
    for (size_t r = 0; r < RP; r++) for (size_t j = 0; j < V; j++) f[r][j] = vdupq_n_f32(0);
    for (size_t c = 0, st = 0; c < ng; c++) {
        int32x4_t acc[RP][V];
        for (size_t r = 0; r < RP; r++) for (size_t j = 0; j < V; j++) acc[r][j] = vdupq_n_s32(0);
        for (const size_t end = st + g / per; st < end; st++) {
            int8x16_t v[V];
            for (size_t j = 0; j < V; j++) v[j] = vld1q_s8(w + j / 4 * pb + st * 64 + j % 4 * 16);
            for (size_t r = 0; r < RP; r++) {
                const int8_t *x = q + r * 2 * k + st * per * 2;
                if constexpr (INT4) { // low nibbles: these 8 steps, high ones: the next
                    const int8x16_t a0 = vld1q_s8(x), a1 = vld1q_s8(x + 16);
                    for (size_t j = 0; j < V; j++) acc[r][j] = vmmlaq_s32(acc[r][j], a0, vshlq_n_s8(v[j], 4));
                    for (size_t j = 0; j < V; j++) acc[r][j] = vmmlaq_s32(acc[r][j], a1, vandq_s8(v[j], vdupq_n_s8(-16)));
                } else {
                    const int8x16_t a0 = vld1q_s8(x);
                    for (size_t j = 0; j < V; j++) acc[r][j] = vmmlaq_s32(acc[r][j], a0, v[j]);
                }
            }
        }
        for (size_t r = 0; r < RP; r++) {
            const float32x4_t s = vcombine_f32(vdup_n_f32(sa[2 * r * ng + c]), vdup_n_f32(sa[(2 * r + 1) * ng + c]));
            for (size_t j = 0; j < V; j++) {
                const float32x2_t ws = vld1_f32(sw + (j / 4 * ng + c) * 8 + j % 4 * 2);
                f[r][j] = vfmaq_f32(f[r][j], vcvtq_f32_s32(acc[r][j]), vmulq_f32(s, vcombine_f32(ws, ws)));
            }
        }
    }
    for (size_t r = 0; r < RP; r++)
        for (size_t j = 0; j < V; j += 2) {
            const float32x4_t b = vld1q_f32(bias + 2 * j);
            float *o = out + 2 * r * stride + 2 * j;
            vst1q_f32(o, vaddq_f32(vcombine_f32(vget_low_f32(f[r][j]), vget_low_f32(f[r][j + 1])), b));
            vst1q_f32(o + stride, vaddq_f32(vcombine_f32(vget_high_f32(f[r][j]), vget_high_f32(f[r][j + 1])), b));
        }
}

template <bool INT4>
void product(const int8_t *q, const float *sa, const int32_t *, size_t rows, const uint8_t *w, const float *sw, size_t panels, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1);
    const auto *wp = reinterpret_cast<const int8_t *>(w);
    size_t jp = 0;
    if (rows <= 4)
        for (; jp + 2 <= panels; jp += 2)
            for (size_t r = 0; r < rows; r += 2) tile<1, 2, INT4>(q + r * k, sa + r * ng, wp + jp * pb, sw + jp * ng * 8, k, g, bias + jp * 8, out + r * stride + jp * 8, stride);
    for (; jp < panels; jp++)
        for (size_t r = 0; r < rows;) {
            const size_t left = (rows - r) / 2, n = left >= 4 ? 4 : left >= 2 ? 2 : 1;
            (n == 4 ? tile<4, 1, INT4> : n == 2 ? tile<2, 1, INT4> : tile<1, 1, INT4>)
                (q + r * k, sa + r * ng, wp + jp * pb, sw + jp * ng * 8, k, g, bias + jp * 8, out + r * stride + jp * 8, stride);
            r += 2 * n;
        }
}
} // namespace

Products products_i8mm() { return {product<false>, product<true>}; }

} // namespace tinyasrpp
#endif
