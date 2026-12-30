// Small pieces both encoders are made of.
#pragma once
#include <cstring>
#include "par.h"
#include "tensors.h"

namespace tinyasrpp {

constexpr size_t RB = 64; // rows at a time in the row-wise parts of a layer, so that buffers stay in the cache

inline void add(float *x, const float *y, size_t n) { for (size_t i = 0; i < n; i++) x[i] += y[i]; }
inline void swoosh_l(Vec &x) { loops().swoosh(x.data(), x.size(), 4.0f, 0.035f); }
inline void swoosh_r(Vec &x) { loops().swoosh(x.data(), x.size(), 1.0f, 0.3132617f); }

// orig + (x - orig) * scale per channel, into x.
inline void bypass(const float *orig, float *x, size_t rows, const Vec &scale) {
    const size_t d = scale.size();
    for (size_t r = 0; r < rows; r++, orig += d, x += d)
        for (size_t c = 0; c < d; c++) x[c] = orig[c] + (x[c] - orig[c]) * scale[c];
}

// x (t rows) += f(rows of x, first row, how many), block by block.
template <class F> void add_rows(Vec &x, size_t t, size_t work, const F &f) {
    const size_t d = x.size() / t;
    par::chunks(t, par::block_rows(t, RB), work, [&](size_t, size_t r0, size_t r) {
        const Vec y = f(&x[r0 * d], r0, r);
        add(&x[r0 * d], y.data(), r * d);
    });
}

// cat(cache, now) and the cache moved on by as many rows; without a cache: now.
inline Vec cat_cache(Vec *cache, Vec now) {
    if (!cache) return now;
    const size_t keep = cache->size();
    Vec all = std::move(*cache);
    all.insert(all.end(), now.begin(), now.end());
    cache->assign(all.end() - static_cast<ptrdiff_t>(keep), all.end());
    return all;
}

// (rows x cols) -> (cols x rows)
inline Vec transpose(const float *x, size_t rows, size_t cols) {
    Vec t(rows * cols);
    for (size_t r = 0; r < rows; r++) for (size_t c = 0; c < cols; c++) t[c * rows + r] = x[r * cols + c];
    return t;
}

} // namespace tinyasrpp
