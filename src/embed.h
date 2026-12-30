// The front end both encoders share: three 3x3 convolutions and a ConvNeXt block on channels-last images, then a projection.
#pragma once
#include <array>
#include "tensors.h"

namespace tinyasrpp {

class Embed {
public:
    using Act = void (*)(Vec &);
    static constexpr size_t FW = 19;  // frequency width after the convolutions
    static constexpr size_t C3 = 128; // their channels
    static constexpr size_t ROW = FW * C3;
    // convs: the tensors' numbers; ch0, ch1: channels after the first two; act, act_mid: after each and inside ConvNeXt
    Embed(Tensors &w, size_t d0, const std::array<const char *, 3> &convs, size_t ch0, size_t ch1, Act act, Act act_mid);
    // Features (t x 80) -> images; t becomes (t - 7) / 2. `pad`: rows of zeros before and after.
    Vec convs(const float *feats, size_t &t, size_t pad) const;
    // ConvNeXt; the first and last 3 of t_in rows are context only.
    Vec convnext(const Vec &rows, size_t t_in) const;
    Linear out;

private:
    Linear c0_, c1_, c2_, pw1_, pw2_;
    Vec dw_w_, dw_b_; // 7 x 7 taps x channels
    Act act_, act_mid_;
};

} // namespace tinyasrpp
