#include "kernels.h"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include "loops.inl"
#include "par.h"
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define TINYASRPP_X64
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#define TINYASRPP_ARM64
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif
#endif

namespace tinyasrpp {
using par::div_ceil;

namespace {
constexpr size_t MB = 64; // rows per cache block

std::string_view env(const char *name) {
    const char *v = std::getenv(name);
    return v ? v : "";
}

// Byte and nibble of weight (output o of a panel, step kk).
struct Place { size_t byte; bool high; };
Place place(bool int4, size_t o, size_t kk) {
    if (path() == Path::Dot) {
        const size_t b = o * 4 + kk % 4;
        return int4 ? Place{b + (kk / 8) * 32, (kk / 4) % 2 == 1} : Place{b + (kk / 4) * 32, false};
    }
    const size_t b = (o / 2) * 16 + (o % 2) * 8 + kk % 8;
    return int4 ? Place{b + (kk / 16) * 64, (kk / 8) % 2 == 1} : Place{b + (kk / 8) * 64, false};
}

// Whether the activations are interleaved in pairs of rows.
bool in_pairs() { return path() != Path::Dot && path() != Path::X86; }

// Rows of `a` as int8 with one scale per row and group. For `sdot` and x86 plain rows; for the others interleaved in pairs like
// the weights: every 16 bytes are 8 steps of row 2p, then 8 of row 2p + 1 (zeros when there is none).
// sum: the sums of the codes per row and group, for x86.
// wide: row r becomes rows 2r and 2r + 1, x = (255 hi + lo) * max / 32512.
struct Act { std::vector<int8_t> q; Vec s; std::vector<int32_t> sum; };
Act pack_act(const float *a, size_t m, size_t k, size_t g, bool wide) {
    const bool pairs = in_pairs();
    const size_t ng = k / g, per = wide ? 2 : 1, rows = pairs ? div_ceil(m * per, 2) * 2 : m * per, stride = pairs ? 16 : 8;
    Act r{std::vector<int8_t>(rows * k), Vec(rows * ng), std::vector<int32_t>(rows * ng)};
    const auto row = [&](size_t i) { return r.q.data() + (pairs ? i / 2 * 2 * k + i % 2 * 8 : i * k); };
    const Loops &l = loops();
    for (size_t i = 0; i < m; i++)
        for (size_t c = 0; c < ng; c++) {
            const float *x = a + i * k + c * g;
            const float max = l.absmax(x, g), top = wide ? 32512.0f : 127.0f, inv = max > 0.0f ? top / max : 0.0f;
            const size_t at = c * g / 8 * stride;
            if (wide) {
                l.quant16(x, g, inv, row(2 * i) + at, row(2 * i + 1) + at, stride);
                r.s[2 * i * ng + c] = pairs ? max / top * 255.0f : 255.0f * max / top; // the last bit differs, as upstream
                r.s[(2 * i + 1) * ng + c] = max / top;
            } else {
                l.quant8(x, g, inv, row(i) + at, stride);
                r.s[i * ng + c] = max / top;
                if (path() == Path::X86) {
                    const int8_t *codes = row(i) + at;
                    int32_t sum = 0;
                    for (size_t j = 0; j < g; j++) sum += codes[j];
                    r.sum[i * ng + c] = sum;
                }
            }
        }
    return r;
}

template <bool INT4>
void product(const int8_t *q, const float *sa, const int32_t *, size_t rows, const uint8_t *w, const float *sw, size_t panels, size_t k, size_t g, const float *bias, float *out, size_t stride) {
    const size_t ng = k / g, pb = k * 8 / (INT4 ? 2 : 1);
    for (size_t jp = 0; jp < panels; jp++)
        for (size_t p = 0; p < rows; p++) {
            float f[8] = {};
            for (size_t c = 0; c < ng; c++) {
                int32_t d[8] = {};
                for (size_t st = c * g / 8; st < (c + 1) * g / 8; st++) {
                    const int8_t *x = q + p / 2 * 2 * k + st * 16 + p % 2 * 8;
                    const uint8_t *wb = w + jp * pb + (INT4 ? st / 2 : st) * 64;
                    for (size_t o = 0; o < 8; o++, wb += 8) {
                        int32_t t = 0;
                        if (!INT4) for (size_t i = 0; i < 8; i++) t += x[i] * static_cast<int8_t>(wb[i]);
                        else if (st % 2) for (size_t i = 0; i < 8; i++) t += x[i] * static_cast<int8_t>(wb[i] & 0xf0);
                        else for (size_t i = 0; i < 8; i++) t += x[i] * static_cast<int8_t>(static_cast<uint8_t>(wb[i] << 4));
                        d[o] += t;
                    }
                }
                for (size_t o = 0; o < 8; o++) f[o] += static_cast<float>(d[o]) * (sa[p * ng + c] * sw[(jp * ng + c) * 8 + o]);
            }
            for (size_t o = 0; o < 8; o++) out[p * stride + jp * 8 + o] = f[o] + bias[jp * 8 + o];
        }
}

#ifdef TINYASRPP_ARM64
// sdot, smmla
std::pair<bool, bool> cpu_features() {
#if defined(__APPLE__)
    const auto has = [](const char *name) {
        uint32_t v = 0;
        size_t n = sizeof v;
        return sysctlbyname(name, &v, &n, nullptr, 0) == 0 && v != 0;
    };
    return {has("hw.optional.arm.FEAT_DotProd"), has("hw.optional.arm.FEAT_I8MM")};
#elif defined(__linux__)
    return {(getauxval(16 /* AT_HWCAP */) >> 20) & 1, (getauxval(26 /* AT_HWCAP2 */) >> 13) & 1};
#elif defined(_WIN32)
    return {IsProcessorFeaturePresent(43 /* PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE */) != 0, false};
#else
    return {false, false};
#endif
}
#endif

#ifdef TINYASRPP_X64
// The level of the kernels for this CPU. TINYASR_X86=sse2|avx2 and TINYASR_INT_X86=avx2|avxvnni lower it, for tests.
enum class X86 { None, Avx2, AvxVnni, Avx512 };
X86 x86() {
    static const X86 level = [] {
        const auto cpuid = [](unsigned leaf, unsigned sub, unsigned (&r)[4]) { // eax, ebx, ecx, edx
#ifdef _MSC_VER
            __cpuidex(reinterpret_cast<int *>(r), static_cast<int>(leaf), static_cast<int>(sub));
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        const auto bit = [](unsigned v, int b) { return (v >> b & 1) != 0; };
        unsigned zero[4], one[4], seven[4], more[4] = {};
        cpuid(0, 0, zero);
        cpuid(1, 0, one);
        if (zero[0] < 7 || !bit(one[2], 27 /* osxsave */) || !bit(one[2], 28 /* avx */) || !bit(one[2], 12 /* fma */)) return X86::None;
#ifdef _MSC_VER
        const auto os = static_cast<unsigned>(_xgetbv(0));
#else
        unsigned os, high;
        __asm__("xgetbv" : "=a"(os), "=d"(high) : "c"(0));
#endif
        cpuid(7, 0, seven);
        if ((os & 0x06) != 0x06 || !bit(seven[1], 5 /* avx2 */)) return X86::None; // the OS keeps the ymm registers
        if (seven[0] >= 1) cpuid(7, 1, more);
        const std::string_view all = env("TINYASR_X86"), ints = env("TINYASR_INT_X86");
        if (all == "sse2" || all == "avx") return X86::None;
        if (ints == "avx2") return X86::Avx2;
        // shortcut: macOS turns the zmm registers on at their first use, so Intel Macs get AVX2, until someone needs more.
        // An AVX-512 CPU without VNNI (Skylake-X) gets AVX2 too.
        const bool avx512 = (os & 0xe6) == 0xe6 && bit(seven[1], 16 /* f */) && bit(seven[1], 17 /* dq */) && bit(seven[1], 30 /* bw */) &&
                            bit(seven[1], 31 /* vl */) && bit(seven[2], 11 /* vnni */);
        if (avx512 && all.empty() && ints.empty()) return X86::Avx512;
        return bit(more[0], 4 /* avx-vnni */) ? X86::AvxVnni : X86::Avx2;
    }();
    return level;
}
#endif

Product product_for(bool int4) {
    static const Products p = [] {
#ifdef TINYASRPP_ARM64
        if (path() == Path::Dot) return products_dot();
        if (path() == Path::Mmla) return products_i8mm();
        if (path() == Path::Neon) return products_neon();
#endif
#ifdef TINYASRPP_X64
        if (path() == Path::X86) return x86() == X86::Avx512 ? products_avx512() : x86() == X86::AvxVnni ? products_avxvnni() : products_avx2();
#endif
        return Products{product<false>, product<true>};
    }();
    return int4 ? p.int4 : p.int8;
}

// The cache-blocked loop around `Loops::rows`. panel(jp, scratch): the f32 weights of panel jp, stored or widened.
template <class Panel> Vec blocked(const float *a, size_t m, size_t n, size_t k, const float *bias, bool widens, const Panel &panel) {
    Vec out(m * n);
    par::chunks(m, par::block_rows(m, MB), m * n * k, [&](size_t, size_t i0, size_t nr) {
        Vec scratch(widens ? k * NR : 0);
        for (size_t jp = 0, j0 = 0; j0 < n; jp++, j0 += NR) {
            const size_t cols = std::min(NR, n - j0);
            float init[NR] = {};
            if (bias) std::copy_n(bias + j0, cols, init);
            loops().rows(a + i0 * k, nr, k, panel(jp, scratch.data()), init, &out[i0 * n + j0], n, cols);
        }
    });
    return out;
}
} // namespace

const Loops &loops() {
    static const Loops l = [] {
#ifdef TINYASRPP_X64
        if (x86() != X86::None) return x86() == X86::Avx512 ? loops_avx512() : loops_avx2();
#endif
        Loops p = all_loops();
#ifdef TINYASRPP_ARM64
        use_neon(p);
#endif
        return p;
    }();
    return l;
}

Path path() {
    static const Path p = [] {
#ifdef TINYASRPP_ARM64
        const std::string_view v = env("TINYASR_KERNEL");
        const auto [dot, i8mm] = cpu_features();
        if (v == "f32") return Path::F32;
        if (v == "scalar") return Path::Scalar;
        if (v == "neon") return Path::Neon;
        if (v == "dot" && dot) return Path::Dot;
        if (v == "i8mm" && i8mm && dot) return Path::Mmla;
#ifndef __APPLE__ // there sdot is as fast, and does not need rows in pairs
        if (i8mm && dot) return Path::Mmla;
#endif
        return dot ? Path::Dot : Path::Neon;
#else
        const std::string_view v = env("TINYASR_INT8");
        if (v == "0") return Path::F32;
        if (v == "scalar") return Path::Scalar;
#ifdef TINYASRPP_X64
        if (x86() != X86::None) return Path::X86;
#endif
        return v == "1" ? Path::Scalar : Path::F32;
#endif
    }();
    return p;
}

const char *kernels_name() {
#ifdef TINYASRPP_X64
    if (path() == Path::X86) return x86() == X86::Avx512 ? "avx512" : x86() == X86::AvxVnni ? "avxvnni" : "avx2";
#endif
    return path() == Path::F32 ? "f32" : path() == Path::Neon ? "neon" : path() == Path::Dot ? "dot" : path() == Path::Mmla ? "i8mm" : "scalar";
}

float log_sum_exp(const float *v, size_t n, float m) {
    Vec e(n);
    loops().exp_sub(e.data(), v, m, n);
    float s = 0;
    for (float x : e) s += x;
    return m + std::log(s);
}

Packed Packed::from_rows(const float *b, size_t n, size_t k, size_t stride) {
    Packed r{n, k, Vec(div_ceil(n, NR) * k * NR)};
    for (size_t j = 0; j < n; j++)
        for (size_t p = 0; p < k; p++) r.data[((j / NR) * k + p) * NR + j % NR] = b[j * stride + p];
    return r;
}

Packed Packed::from_cols(const float *b, size_t k, size_t n, size_t stride) {
    Packed r{n, k, Vec(div_ceil(n, NR) * k * NR)};
    for (size_t p = 0; p < k; p++)
        for (size_t j0 = 0; j0 < n; j0 += NR) std::copy_n(b + p * stride + j0, std::min(NR, n - j0), &r.data[((j0 / NR) * k + p) * NR]);
    return r;
}

Vec gemm(const float *a, size_t m, const Packed &b, const float *bias) {
    return blocked(a, m, b.n, b.k, bias, false, [&](size_t jp, float *) { return &b.data[jp * b.k * NR]; });
}

Quant::Quant(size_t n_, size_t k_, size_t group_, bool int4_, const Code &code, const Scale &scale) : n(n_), k(k_), group(group_), int4(int4_) {
    assert(n > 0 && group > 0 && group % 16 == 0 && k % group == 0);
    const size_t np = div_ceil(n, 8), pb = panel_bytes(), ng = k / group;
    w.resize(np * pb);
    s.resize(np * ng * 8);
    std::vector<Place> places; // of output 0; the next outputs are a fixed step on
    for (size_t kk = 0; kk < k; kk++) places.push_back(place(int4, 0, kk));
    const size_t step = place(int4, 1, 0).byte;
    for (size_t j = 0; j < n; j++) {
        uint8_t *panel = &w[j / 8 * pb + j % 8 * step];
        for (size_t kk = 0; kk < k; kk++) {
            const auto v = static_cast<uint8_t>(code(j, kk));
            const Place p = places[kk];
            if (int4) panel[p.byte] = static_cast<uint8_t>(panel[p.byte] | (p.high ? v << 4 : v & 15));
            else panel[p.byte] = v;
        }
        for (size_t c = 0; c < ng; c++) s[(j / 8 * ng + c) * 8 + j % 8] = scale(j, c) / (int4 ? 16.0f : 1.0f);
    }
}

void Quant::widen(size_t jp, float *out) const {
    std::fill_n(out, k * NR, 0.0f);
    for (size_t j = jp * NR; j < std::min(n, (jp + 1) * NR); j++) {
        const uint8_t *panel = &w[j / 8 * panel_bytes()];
        const float *sc = &s[j / 8 * (k / group) * 8 + j % 8];
        for (size_t kk = 0; kk < k; kk++) {
            const Place p = place(int4, j % 8, kk);
            const uint8_t b = panel[p.byte];
            const auto v = static_cast<int8_t>(!int4 ? b : p.high ? b & 0xf0 : static_cast<uint8_t>(b << 4));
            out[kk * NR + j % NR] = static_cast<float>(v) * sc[kk / group * 8];
        }
    }
}

Quant Quant::dynamic(size_t n, size_t k, size_t group, const Fill &fill) {
    Quant r;
    r.n = n, r.k = k, r.group = group;
    const size_t np = div_ceil(n, 8), ng = k / group, pb = r.panel_bytes(), run = path() == Path::Dot ? 4 : 8;
    r.w.resize(np * pb);
    r.s.resize(np * ng * 8);
    float x[8][64];
    int8_t q[64];
    for (size_t jp = 0; jp < np; jp++)
        for (size_t c = 0; c < ng; c++) {
            fill(jp, c, x);
            for (size_t o = 0; o < 8; o++) {
                const float max = loops().absmax(x[o], group);
                loops().quant8(x[o], group, max > 0.0f ? 127.0f / max : 0.0f, q, 8);
                r.s[(jp * ng + c) * 8 + o] = max / 127.0f;
                uint8_t *to = &r.w[jp * pb + place(false, o, c * group).byte];
                for (size_t p = 0; p < group; p += run) std::memcpy(to + p * 8, q + p, run);
            }
        }
    return r;
}

Vec Quant::gemm(const float *a, size_t m, const float *bias, bool wide) const {
    if (path() == Path::F32)
        return blocked(a, m, n, k, bias, true, [&](size_t jp, float *scratch) { widen(jp, scratch); return scratch; });
    const size_t ng = k / group, pb = panel_bytes(), np = div_ceil(n, 8), whole = n / 8, per = wide ? 2 : 1;
    const Product mul = product_for(int4);
    Vec out(m * per * n), b(np * 8);
    if (bias && !wide) std::copy_n(bias, n, b.data());
    // all rows of `act` times panels jp0..jp1 into the rows of the product at o
    const auto block = [&](const Act &act, size_t rows, size_t jp0, size_t jp1, float *o) {
        const size_t even = in_pairs() ? rows / 2 * 2 : rows, last = std::min(jp1, whole), first = jp0 * 8;
        // rows r..r + count times panels jp..jp + panels
        const auto run = [&](size_t r, size_t count, size_t jp, size_t panels, float *to, size_t stride) {
            mul(&act.q[r * k], &act.s[r * ng], &act.sum[r * ng], count, &w[jp * pb], &s[jp * ng * 8], panels, k, group, &b[jp * 8], to, stride);
        };
        if (even && last > jp0) run(0, even, jp0, last - jp0, o + first, n);
        // the last, narrower panel and an odd last row go through a buffer
        if (even && whole < jp1) {
            Vec part(even * 8);
            run(0, even, whole, 1, part.data(), 8);
            for (size_t r = 0; r < even; r++) std::copy_n(&part[r * 8], n % 8, o + r * n + whole * 8);
        }
        if (even < rows) {
            const size_t wide_n = (jp1 - jp0) * 8;
            Vec part(2 * wide_n);
            run(even, 2, jp0, jp1 - jp0, part.data(), wide_n);
            std::copy_n(part.data(), std::min(wide_n, n - first), o + even * n + first);
        }
    };
    const size_t rows = par::block_rows(m * per, 32) / per, work = m * per * n * k, t = par::threads();
    if (t > 1 && div_ceil(m, rows) < 2 * t && np >= 2 * t && work >= par::MIN_WORK) { // few rows: split the outputs instead
        const Act act = pack_act(a, m, k, group, wide);
        par::chunks(np, div_ceil(np, 4 * t), work, [&](size_t, size_t jp, size_t panels) { block(act, m * per, jp, jp + panels, out.data()); });
    } else {
        par::chunks(m, rows, work, [&](size_t, size_t r0, size_t nr) { block(pack_act(a + r0 * k, nr, k, group, wide), nr * per, 0, np, &out[r0 * per * n]); });
    }
    if (!wide) return out;
    Vec both(m * n);
    for (size_t r = 0; r < m; r++) {
        const float *hi = &out[2 * r * n], *lo = hi + n;
        if (bias) for (size_t j = 0; j < n; j++) both[r * n + j] = hi[j] + lo[j] + bias[j];
        else for (size_t j = 0; j < n; j++) both[r * n + j] = hi[j] + lo[j];
    }
    return both;
}

QuantF::QuantF(size_t n_, size_t k_, const Code &code, const std::function<float(size_t)> &scale) : n(n_), k(k_) {
    if (path() != Path::F32 && path() != Path::Scalar && path() != Path::X86 && k % 16 == 0) {
        wide.emplace(n, k, k, false, code, [&](size_t j, size_t) { return scale(j); });
        return;
    }
    q.resize(div_ceil(n, NR) * k * NR);
    s.resize(div_ceil(n, NR) * NR);
    for (size_t j = 0; j < n; j++) {
        for (size_t p = 0; p < k; p++) q[(j / NR * k + p) * NR + j % NR] = static_cast<int8_t>(code(j, p));
        s[j] = scale(j);
    }
}

Vec QuantF::gemm(const float *a, size_t m, const float *bias) const {
    if (wide) return wide->gemm(a, m, bias, true);
    if (m > 8) // each weight times its scale first; for few rows (decoding) the sums are scaled instead
        return blocked(a, m, n, k, bias, true, [&](size_t jp, float *o) {
            for (size_t p = 0; p < k; p++)
                for (size_t l = 0; l < NR; l++) o[p * NR + l] = static_cast<float>(q[(jp * k + p) * NR + l]) * s[jp * NR + l];
            return o;
        });
    Vec out(m * n), init(s.size());
    if (bias) std::copy_n(bias, n, init.data());
    par::chunks(div_ceil(n, NR), 8, m * n * k, [&](size_t, size_t jp, size_t panels) {
        const size_t j0 = jp * NR, w = panels * NR;
        Vec o(m * w);
        loops().rows_q8(a, m, k, &q[j0 * k], &s[j0], &init[j0], panels, o.data(), w);
        for (size_t r = 0; r < m; r++) std::copy_n(&o[r * w], std::min(w, n - j0), &out[r * n + j0]);
    });
    return out;
}

// The attention products in int8, where the kernels for that are fast and there is enough to multiply.
static bool attn_int8(size_t rows, size_t tk) { return (path() == Path::Dot || path() == Path::Mmla) && rows >= 128 && tk >= 128; }

Vec attn_qk(const float *q, size_t rows, const Vec &k, size_t tk, size_t dh, size_t stride, size_t col0) {
    if (attn_int8(rows, tk) && dh >= 16 && dh % 16 == 0) {
        const size_t g = dh % 64 == 0 ? 64 : dh % 32 == 0 ? 32 : 16;
        return Quant::dynamic(tk, dh, g, [&](size_t jp, size_t c, float (*x)[64]) {
            for (size_t o = 0; o < 8; o++) {
                if (jp * 8 + o < tk) std::copy_n(&k[(jp * 8 + o) * stride + col0 + c * g], g, x[o]);
                else std::fill_n(x[o], g, 0.0f);
            }
        }).gemm(q, rows, nullptr);
    }
    return gemm(q, rows, Packed::from_rows(&k[col0], tk, dh, stride), nullptr);
}

Vec attn_wv(const float *att, size_t rows, size_t tk, const Vec &v, size_t dh, size_t stride, size_t col0) {
    if (attn_int8(rows, tk)) {
        const size_t padded = div_ceil(tk, 64) * 64;
        const Quant vq = Quant::dynamic(dh, padded, 64, [&](size_t jp, size_t c, float (*x)[64]) {
            const size_t cols = std::min<size_t>(8, dh - jp * 8), len = std::min<size_t>(64, tk - c * 64);
            std::fill_n(x[0], 8 * 64, 0.0f);
            for (size_t l = 0; l < len; l++)
                for (size_t o = 0; o < cols; o++) x[o][l] = v[(c * 64 + l) * stride + col0 + jp * 8 + o];
        });
        if (padded == tk) return vq.gemm(att, rows, nullptr);
        Vec wide(rows * padded);
        for (size_t r = 0; r < rows; r++) std::copy_n(att + r * tk, tk, &wide[r * padded]);
        return vq.gemm(wide.data(), rows, nullptr);
    }
    return gemm(att, rows, Packed::from_cols(&v[col0], tk, dh, stride), nullptr);
}

} // namespace tinyasrpp
