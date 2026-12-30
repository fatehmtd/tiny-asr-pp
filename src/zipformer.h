// The Zipformer2 encoder (icefall, causal).
#pragma once
#include "model.h"

namespace tinyasrpp {

class Zipformer {
public:
    explicit Zipformer(Tensors &w);
    ~Zipformer();
    size_t dim_in() const;  // width of the first stack, where the language vector is added
    size_t dim_out() const;
    Encoded full(const Vec &feats, size_t t, const Vec &lang) const;
    // One chunk of 2 * chunk + 13 feature frames.
    Encoded chunk(const float *feats, size_t t, const Vec &lang, Vec &embed_cache, States &st, size_t left, size_t processed) const;
    States states(size_t left) const;
    static size_t embed_cache_size();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace tinyasrpp
