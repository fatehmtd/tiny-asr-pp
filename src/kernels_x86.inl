// The x86-64 kernels, included once per level with TINYASRPP_X86 set to it and with that level's compiler flags: 1 AVX2,
// 2 AVX-VNNI, 3 AVX-512 with VNNI. Every level gives the same bits: the integer sums are exact in any order, and the
// floats see the same multiplications and additions (never fused) in the same order as in the portable loops.
#include "kernels.h"
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off) // on by default before Visual Studio 2022
#endif

namespace tinyasrpp {
namespace {

#if TINYASRPP_X86 == 3
using F = __m512;
using I = __m512i;
#define V(op) _mm512_##op
#define VSI(op) _mm512_##op##_si512
static inline I dot(I s, I w, I a) { return _mm512_dpbusd_epi32(s, w, a); }
static inline I codes(const int8_t *q) { return _mm512_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q))); }
static inline I load(const uint8_t *p) { return _mm512_loadu_si512(p); }
#else
using F = __m256;
using I = __m256i;
#define V(op) _mm256_##op
#define VSI(op) _mm256_##op##_si256
#if TINYASRPP_X86 == 2
static inline I dot(I s, I w, I a) { return _mm256_dpbusd_avx_epi32(s, w, a); }
#endif
static inline I codes(const int8_t *q) { return _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q))); }
static inline I load(const uint8_t *p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); }
#endif
constexpr size_t W = sizeof(F) / 4;

// Integer products. A 64-byte block of a panel is 8 outputs x 8 bytes, so a row's 8 codes in every 64-bit lane line up
// with them, and the sums come out as two 32-bit lanes per output. The weights are the unsigned operand: nibble + 8 or
// code + 128, and that much times the sum of the group's activation codes comes off at its end.

// R rows times W outputs: one panel, or with AVX-512 the two at w and w + pb (pb = sb = 0: only one)
template <size_t R, bool INT4>
static inline void tile(const int8_t *q, const float *sa, const int32_t *sum, const uint8_t *w, size_t pb, const float *sw, size_t sb, size_t k, size_t g,
                        const float *bias, float *out, size_t stride) {
    const size_t ng = k / g, per = INT4 ? 16 : 8, half = W == 16 ? pb : 32;
    const I low = V(set1_epi8)(0x0f), eights = V(set1_epi8)(static_cast<char>(0x88));
    F f[R];
    for (size_t r = 0; r < R; r++) f[r] = V(setzero_ps)();
    for (size_t c = 0, b = 0; c < ng; c++) {
        const size_t end = b + g / per;
#if TINYASRPP_X86 == 1
        constexpr int offset = INT4 ? 8 : 0;
        const I ones = V(set1_epi16)(1);
        I acc[R][2];
        for (size_t r = 0; r < R; r++) acc[r][0] = acc[r][1] = VSI(setzero)();
        while (b < end) {
            if (INT4) { // up to 4 blocks fit 16-bit sums: 16 x 15 x 127 < 2^15
                I s[R][2];
                for (size_t r = 0; r < R; r++) s[r][0] = s[r][1] = VSI(setzero)();
                for (const size_t stop = end - b < 4 ? end : b + 4; b < stop; b++)
                    for (size_t h = 0; h < 2; h++) {
                        const I v = VSI(xor)(load(w + b * 64 + h * half), eights), lo = VSI(and)(v, low), hi = VSI(and)(V(srli_epi16)(v, 4), low);
                        for (size_t r = 0; r < R; r++) {
                            const int8_t *x = q + r * k + b * 16;
                            s[r][h] = V(add_epi16)(s[r][h], V(add_epi16)(V(maddubs_epi16)(lo, codes(x)), V(maddubs_epi16)(hi, codes(x + 8))));
                        }
                    }
                for (size_t r = 0; r < R; r++) for (size_t h = 0; h < 2; h++) acc[r][h] = V(add_epi32)(acc[r][h], V(madd_epi16)(s[r][h], ones));
            } else { // code + 128 would not fit 16 bits: |w| times the activation with w's sign, no offset
                for (size_t h = 0; h < 2; h++) {
                    const I v = load(w + b * 64 + h * half), a = V(abs_epi8)(v);
                    for (size_t r = 0; r < R; r++)
                        acc[r][h] = V(add_epi32)(acc[r][h], V(madd_epi16)(V(maddubs_epi16)(a, V(sign_epi8)(codes(q + r * k + b * 8), v)), ones));
                }
                b++;
            }
        }
#else
        constexpr int offset = INT4 ? 8 : 128;
        constexpr size_t S = R <= 2 ? 2 : 1; // few rows: two sets of sums in turn, so that no step waits for the last
        I acc[S][R][2];
        for (size_t t = 0; t < S; t++) for (size_t r = 0; r < R; r++) acc[t][r][0] = acc[t][r][1] = VSI(setzero)();
        while (b < end)
            for (size_t t = 0; t < S && b < end; t++, b++)
                for (size_t h = 0; h < 2; h++) {
                    const I v = VSI(xor)(load(w + b * 64 + h * half), INT4 ? eights : V(set1_epi8)(static_cast<char>(0x80)));
                    const I lo = INT4 ? VSI(and)(v, low) : v, hi = VSI(and)(V(srli_epi16)(v, 4), low);
                    for (size_t r = 0; r < R; r++) {
                        const int8_t *x = q + r * k + b * per;
                        acc[t][r][h] = dot(acc[t][r][h], lo, codes(x));
                        if (INT4) acc[t][r][h] = dot(acc[t][r][h], hi, codes(x + 8));
                    }
                }
#endif
        for (size_t r = 0; r < R; r++) {
#if TINYASRPP_X86 == 3
            I x = acc[0][r][0], y = acc[0][r][1];
            if (S == 2) x = V(add_epi32)(x, acc[S - 1][r][0]), y = V(add_epi32)(y, acc[S - 1][r][1]);
            const I even = V(setr_epi32)(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), odd = V(add_epi32)(even, V(set1_epi32)(1));
            I d = V(add_epi32)(V(permutex2var_epi32)(x, even, y), V(permutex2var_epi32)(x, odd, y));
            const F s = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(sw + c * 8)), _mm256_loadu_ps(sw + sb + c * 8), 1);
#else
#if TINYASRPP_X86 == 2
            I x = acc[0][r][0], y = acc[0][r][1];
            if (S == 2) x = V(add_epi32)(x, acc[S - 1][r][0]), y = V(add_epi32)(y, acc[S - 1][r][1]);
#else
            const I x = acc[r][0], y = acc[r][1];
#endif
            I d = _mm256_permute4x64_epi64(_mm256_hadd_epi32(x, y), 0xd8); // hadd leaves outputs 0 1 4 5 2 3 6 7
            const F s = _mm256_loadu_ps(sw + c * 8);
#endif
            d = V(sub_epi32)(d, V(set1_epi32)(offset * sum[r * ng + c]));
            if (INT4) d = V(slli_epi32)(d, 4); // the scales are for 16 times the nibble
            f[r] = V(add_ps)(f[r], V(mul_ps)(V(cvtepi32_ps)(d), V(mul_ps)(V(set1_ps)(sa[r * ng + c]), s)));
        }
    }
    for (size_t r = 0; r < R; r++) {
#if TINYASRPP_X86 == 3
        const __mmask16 m = pb ? 0xffff : 0xff;
        _mm512_mask_storeu_ps(out + r * stride, m, _mm512_add_ps(f[r], _mm512_maskz_loadu_ps(m, bias)));
#else
        (void)pb, (void)sb;
        _mm256_storeu_ps(out + r * stride, _mm256_add_ps(f[r], _mm256_loadu_ps(bias)));
#endif
    }
}

// the last `rows` <= R rows
template <size_t R, bool INT4>
static void tiles(size_t rows, const int8_t *q, const float *sa, const int32_t *sum, const uint8_t *w, size_t pb, const float *sw, size_t sb, size_t k, size_t g,
                  const float *bias, float *out, size_t stride) {
    if (rows == R) tile<R, INT4>(q, sa, sum, w, pb, sw, sb, k, g, bias, out, stride);
    else if constexpr (R > 1) tiles<R - 1, INT4>(rows, q, sa, sum, w, pb, sw, sb, k, g, bias, out, stride);
}

template <bool INT4>
static void product(const int8_t *q, const float *sa, const int32_t *sum, size_t rows, const uint8_t *w, const float *sw, size_t panels, size_t k, size_t g,
                    const float *bias, float *out, size_t stride) {
    constexpr size_t MR = W == 16 ? 6 : 4;
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1);
    for (size_t jp = 0; jp < panels; jp += W / 8) {
        const bool two = W == 16 && jp + 1 < panels;
        for (size_t r = 0; r < rows; r += MR)
            tiles<MR, INT4>(rows - r < MR ? rows - r : MR, q + r * k, sa + r * ng, sum + r * ng, w + jp * pb, two ? pb : 0, sw + jp * ng * 8, two ? ng * 8 : 0, k, g,
                            bias + jp * 8, out + r * stride + jp * 8, stride);
    }
}

#if TINYASRPP_X86 != 2 // AVX-VNNI adds nothing to the float loops of AVX2
constexpr size_t N = NR / W; // vectors per panel row

template <size_t R> static inline void kernel(const float *a, size_t k, const float *panel, const float *init, float *out, size_t stride) {
    F acc[R][N];
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < N; j++) acc[r][j] = V(loadu_ps)(init + j * W);
    for (size_t p = 0; p < k; p++) {
        F b[N];
        for (size_t j = 0; j < N; j++) b[j] = V(loadu_ps)(panel + p * NR + j * W);
        for (size_t r = 0; r < R; r++) {
            const F x = V(set1_ps)(a[r * k + p]);
            for (size_t j = 0; j < N; j++) acc[r][j] = V(add_ps)(acc[r][j], V(mul_ps)(x, b[j]));
        }
    }
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < N; j++) V(storeu_ps)(out + r * stride + j * W, acc[r][j]);
}
template <size_t R> static void kernels(size_t rows, const float *a, size_t k, const float *panel, const float *init, float *out, size_t stride) {
    if (rows == R) kernel<R>(a, k, panel, init, out, stride);
    else if constexpr (R > 1) kernels<R - 1>(rows, a, k, panel, init, out, stride);
}
static void rows(const float *a, size_t m, size_t k, const float *panel, const float *init, float *out, size_t stride, size_t cols) {
    constexpr size_t MR = W == 16 ? 12 : 6;
    float part[MR * NR];
    for (size_t i = 0; i < m; i += MR) {
        const size_t r = m - i < MR ? m - i : MR;
        if (cols == NR) {
            kernels<MR>(r, a + i * k, k, panel, init, out + i * stride, stride);
            continue;
        }
        kernels<MR>(r, a + i * k, k, panel, init, part, NR);
        for (size_t h = 0; h < r; h++) for (size_t l = 0; l < cols; l++) out[(i + h) * stride + l] = part[h * NR + l];
    }
}

// R rows times P panels at a time, for enough independent sums with few rows
template <size_t R, size_t P> static inline void kernel_q8(const float *a, size_t k, const int8_t *q, const float *scale, const float *init, float *out, size_t stride) {
    F acc[R][P * N];
    for (size_t r = 0; r < R; r++) for (size_t j = 0; j < P * N; j++) acc[r][j] = V(setzero_ps)();
    for (size_t p = 0; p < k; p++) {
        F b[P * N];
        for (size_t j = 0; j < P * N; j++) {
            const int8_t *x = q + (j / N * k + p) * NR + j % N * W;
#if TINYASRPP_X86 == 3
            b[j] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x))));
#else
            b[j] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(x))));
#endif
        }
        for (size_t r = 0; r < R; r++) {
            const F x = V(set1_ps)(a[r * k + p]);
            for (size_t j = 0; j < P * N; j++) acc[r][j] = V(add_ps)(acc[r][j], V(mul_ps)(x, b[j]));
        }
    }
    for (size_t r = 0; r < R; r++)
        for (size_t j = 0; j < P * N; j++)
            V(storeu_ps)(out + r * stride + j * W, V(add_ps)(V(loadu_ps)(init + j * W), V(mul_ps)(acc[r][j], V(loadu_ps)(scale + j * W))));
}
template <size_t R> static void rows_q8(const float *a, size_t k, const int8_t *q, const float *scale, const float *init, size_t panels, float *out, size_t stride) {
    constexpr size_t P = (R == 1 ? 4 : R == 2 ? 2 : 1) * (W == 16 && R > 1 ? 2 : 1);
    size_t jp = 0;
    for (; jp + P <= panels; jp += P) kernel_q8<R, P>(a, k, q + jp * k * NR, scale + jp * NR, init + jp * NR, out + jp * NR, stride);
    for (; jp < panels; jp++) kernel_q8<R, 1>(a, k, q + jp * k * NR, scale + jp * NR, init + jp * NR, out + jp * NR, stride);
}
static void rows_q8(const float *a, size_t m, size_t k, const int8_t *q, const float *scale, const float *init, size_t panels, float *out, size_t stride) {
    for (size_t i = 0; i < m;) {
        const size_t r = m - i >= 4 ? 4 : m - i >= 2 ? 2 : 1;
        const float *const ai = a + i * k;
        float *const oi = out + i * stride;
        if (r == 4) rows_q8<4>(ai, k, q, scale, init, panels, oi, stride);
        else if (r == 2) rows_q8<2>(ai, k, q, scale, init, panels, oi, stride);
        else rows_q8<1>(ai, k, q, scale, init, panels, oi, stride);
        i += r;
    }
}
#endif

#undef V
#undef VSI
} // namespace
} // namespace tinyasrpp
#if TINYASRPP_X86 != 2
#define TINYASRPP_OWN_ROWS
#include "loops.inl"
#endif
