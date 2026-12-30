// Matrix products and the elementwise loops around them.
#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>
#include "mathf.h"

namespace tinyasrpp {

// shortcut: big temporaries come from the allocator each time. On a Mac that costs nothing; upstream measured 15% of a
// pass on Android, so give each model a pool of buffers if a profile there shows page faults.
using Vec = std::vector<float>;
constexpr size_t NR = 16; // output columns per weight panel

// How integer weights are multiplied, picked once from the CPU. TINYASR_KERNEL=f32|scalar|neon|dot|i8mm (ARM) and
// TINYASR_INT8=0|scalar (elsewhere) force one, for tests. X86: AVX2 or better, see `x86`.
enum class Path { F32, Scalar, Neon, Dot, Mmla, X86 };
Path path();
const char *kernels_name(); // for tests: which ones run here

// The loops that have a version per instruction set. No aliasing between inputs and outputs except in place (x).
struct Loops {
    // out (row r at r * stride, `cols` columns) = init + rows of a (m x k) times one panel (k x NR)
    void (*rows)(const float *a, size_t m, size_t k, const float *panel, const float *init, float *out, size_t stride, size_t cols);
    // the same with int8 weights, one scale per column applied at the end, and several panels, all NR columns of each
    void (*rows_q8)(const float *a, size_t m, size_t k, const int8_t *panel, const float *scale, const float *init, size_t panels, float *out, size_t stride);
    void (*swoosh)(float *x, size_t n, float shift, float c);                     // softplus(x - shift) - 0.08 x - c
    void (*swash)(float *x, size_t n);                                            // softplus(4 x - 1) / 4 - 0.08 x - 0.0783
    void (*silu)(float *x, size_t n);                                             // x * sigmoid(x)
    void (*sigmoid)(float *x, size_t n);
    void (*mul_sigmoid)(float *o, const float *a, const float *g, size_t n);      // a * sigmoid(g)
    void (*mul_tanh)(float *o, const float *a, const float *g, size_t n);         // a * tanh(g)
    void (*tanh_add)(float *o, const float *a, const float *b, size_t n);         // tanh(a + b)
    void (*exp_sub)(float *o, const float *x, float m, size_t n);                 // exp(x - m)
    void (*lstm)(const float *g, float *c, float *h, size_t n);                   // gates i, f, g, o of n each
    void (*softmax)(float *x, size_t n);
    void (*gelu)(float *x, size_t n);                                             // x / 2 * (1 + erf(x / sqrt 2))
    void (*layer_norm)(float *x, size_t d, const float *w, const float *b);       // one row; eps 1e-5
    float (*sum_sq)(const float *x, size_t n);
    float (*sum_diff_sq)(const float *x, const float *b, size_t n);
    // o[c] = init[c] + the sum over taps of w[tap][c] * x[tap][c], in tap order
    void (*taps)(float *o, const float *init, const float *const *w, const float *const *x, size_t taps, size_t n);
    // relu of a convolution in groups of 4 channels: w is (d / 4) x k1 x 4 inputs x 4 outputs, x k1 rows of d
    void (*dec_conv)(const float *w, const float *x, size_t d, size_t k1, float *o);
    // n is a multiple of 16; every 8 codes go `stride` bytes after the last 8
    float (*absmax)(const float *x, size_t n);
    void (*quant8)(const float *x, size_t n, float inv, int8_t *q, size_t stride);                // round(x * inv)
    void (*quant16)(const float *x, size_t n, float inv, int8_t *hi, int8_t *lo, size_t stride);  // 255 hi + lo; ARM only
};
const Loops &loops();

// Whole panels of `Quant` times rows of int8 activations (see `Act` in kernels.cpp), plus bias.
// sum: of the activation codes per row and group (x86 only)
using Product = void (*)(const int8_t *q, const float *sa, const int32_t *sum, size_t rows, const uint8_t *w, const float *sw, size_t panels, size_t k, size_t g,
                         const float *bias, float *out, size_t stride);
struct Products { Product int8, int4; };

// One file per instruction set.
void use_neon(Loops &l);
Products products_neon();
Products products_dot();
Products products_i8mm();
Loops loops_avx2();
Loops loops_avx512();
Products products_avx2();
Products products_avxvnni();
Products products_avx512();

float log_sum_exp(const float *v, size_t n, float m); // m: the largest of v

// f32 weights as panels of NR output columns, k-major inside a panel, zero-padded.
struct Packed {
    size_t n = 0, k = 0;
    Vec data;
    static Packed from_rows(const float *b, size_t n, size_t k, size_t stride); // row j: output j's weights
    static Packed from_cols(const float *b, size_t k, size_t n, size_t stride); // column j: output j's weights
};

using Code = std::function<int(size_t, size_t)>;
using Scale = std::function<float(size_t, size_t)>;

// int4 or int8 weights with one scale per `group` of a row, in panels of 8 outputs. Every 64 bytes of a panel are 4
// pairs of outputs (2p, 2p + 1) x 8 steps of k each, the operand of `smmla`; int4: the low nibbles are the 8 steps at k,
// the high ones those at k + 8. For `sdot` (Path::Dot) every 32 bytes are 8 outputs x 4 steps of k, the high nibbles
// those at k + 4. The kernels read a nibble as 16 times its value, so int4 scales are stored / 16.
// Activations are quantized per call to int8, per row and group.
struct Quant {
    size_t n = 0, k = 0, group = 0;
    bool int4 = false;
    std::vector<uint8_t> w;
    Vec s; // panels x groups x 8
    Quant() = default;
    // group: a multiple of 16 that divides k
    Quant(size_t n, size_t k, size_t group, bool int4, const Code &code, const Scale &scale);
    // int8 weights computed on the fly: fill(jp, c, x) writes the 8 rows of panel jp, group c, zeros beyond n
    using Fill = std::function<void(size_t, size_t, float (*)[64])>;
    static Quant dynamic(size_t n, size_t k, size_t group, const Fill &fill);
    // wide: activations with 16 bits, for layers where 8 would cost accuracy (ARM's integer paths only)
    Vec gemm(const float *a, size_t m, const float *bias, bool wide = false) const;
    size_t panel_bytes() const { return k * 8 / (int4 ? 2 : 1); }
    void widen(size_t jp, float *out) const; // f32 panel jp (k x NR)
};

// int8 weights with one scale per output, for layers where int8 activations would cost accuracy: multiplied in f32, or
// with 16-bit activations where there are ARM integer kernels.
struct QuantF {
    size_t n = 0, k = 0;
    std::vector<int8_t> q; // panels x k x NR
    Vec s;
    std::optional<Quant> wide; // then q and s are empty
    QuantF() = default;
    QuantF(size_t n, size_t k, const Code &code, const std::function<float(size_t)> &scale);
    Vec gemm(const float *a, size_t m, const float *bias) const;
};

// out (m x n) = a (m x k) W^T + bias
Vec gemm(const float *a, size_t m, const Packed &b, const float *bias);
// Attention: q (rows x dh) times the transpose of k (tk rows of dh at column col0 of rows of `stride`) -> rows x tk;
// weights (rows x tk) times v (tk rows, likewise) -> rows x dh.
Vec attn_qk(const float *q, size_t rows, const Vec &k, size_t tk, size_t dh, size_t stride, size_t col0);
Vec attn_wv(const float *att, size_t rows, size_t tk, const Vec &v, size_t dh, size_t stride, size_t col0);

struct Linear {
    std::optional<Packed> f; // exactly one of the three
    std::optional<Quant> q;
    std::optional<QuantF> i8;
    Vec b; // empty: none
    size_t n() const { return f ? f->n : q ? q->n : i8->n; }
    Vec apply(const float *x, size_t m) const {
        const float *bias = b.empty() ? nullptr : b.data();
        return f ? gemm(x, m, *f, bias) : q ? q->gemm(x, m, bias) : i8->gemm(x, m, bias);
    }
    Vec apply(const Vec &x, size_t m) const { return apply(x.data(), m); }
};

} // namespace tinyasrpp
