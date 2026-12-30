// The Zapformer encoder (zapformer_v10, causal).
#pragma once
#include "model.h"

namespace tinyasrpp {

class Zapformer {
public:
    explicit Zapformer(Tensors &w);
    ~Zapformer();
    size_t dim_in() const;
    size_t dim_out() const;
    // Features (t x 80) -> frames at 25 Hz. chunk (frames at 50 Hz): every chunk sees itself and `left` frames before; 0:
    // everything.
    Encoded encode(const Vec &feats, size_t t, const Vec &lang, size_t chunk, size_t left) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace tinyasrpp
