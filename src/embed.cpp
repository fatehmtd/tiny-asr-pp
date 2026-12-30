#include "embed.h"
#include "fbank.h"
#include "layers.h"

namespace tinyasrpp {
namespace {
// 3x3 convolution of a channels-last image (t x f x cin) without time padding, with `pf` columns of frequency padding.
// The output has `pad` rows of zeros before and after.
Vec conv3(const float *x, size_t &t, size_t &f, size_t cin, const Linear &lin, size_t st, size_t sf, size_t pf, size_t pad, Embed::Act act) {
    const size_t to = (t - 3) / st + 1, fo = (f + 2 * pf - 3) / sf + 1, n = lin.n();
    const size_t tb = std::max<size_t>((1 << 18) / (fo * 9 * cin), 1); // about 256 Ki values of im2col at a time
    Vec y((to + 2 * pad) * fo * n);
    par::chunks(to, tb, to * fo * 9 * cin * n, [&](size_t, size_t i0, size_t nb) {
        Vec col(nb * fo * 9 * cin);
        for (size_t i = i0; i < i0 + nb; i++)
            for (size_t j = 0; j < fo; j++)
                for (size_t a = 0; a < 3; a++)
                    for (size_t b = 0; b < 3; b++) {
                        const size_t ff = j * sf + b; // shifted by pf
                        if (ff >= pf && ff - pf < f) std::copy_n(x + ((i * st + a) * f + ff - pf) * cin, cin, &col[(((i - i0) * fo + j) * 9 + a * 3 + b) * cin]);
                    }
        Vec yb = lin.apply(col, nb * fo);
        act(yb);
        std::copy(yb.begin(), yb.end(), y.begin() + static_cast<ptrdiff_t>((pad + i0) * fo * n));
    });
    t = to;
    f = fo;
    return y;
}
} // namespace

Embed::Embed(Tensors &w, size_t d0, const std::array<const char *, 3> &convs, size_t ch0, size_t ch1, Act act, Act act_mid) : act_(act), act_mid_(act_mid) {
    const std::string conv = "encoder_embed.conv.", next = "encoder_embed.convnext.";
    c0_ = w.conv_linear(conv + convs[0], ch0, 1);
    c1_ = w.conv_linear(conv + convs[1], ch1, ch0);
    c2_ = w.conv_linear(conv + convs[2], C3, ch1);
    pw1_ = w.linear(next + "pointwise_conv1", true, 0, C3);
    pw2_ = w.linear(next + "pointwise_conv2", true, C3, pw1_.n());
    dw_w_ = transpose(w.vec(next + "depthwise_conv.weight", C3 * 49).data(), C3, 49);
    dw_b_ = w.vec(next + "depthwise_conv.bias", C3);
    const Tensor t = w.take("encoder_embed.out.weight");
    if (t.rows() != d0 || t.cols() != ROW) throw Error(SHAPE);
    out.b = w.vec("encoder_embed.out.bias", d0);
    const auto perm = [](size_t p) { return (p % C3) * FW + p / C3; }; // (frequency, channel) from PyTorch's (channel, frequency)
    if (t.per_row(ROW)) {
        out.i8.emplace(d0, ROW, [&](size_t j, size_t p) { return t.code(j, perm(p)); }, [&](size_t j) { return t.scale(j, 0); });
    } else {
        const Vec v = t.floats();
        Vec pv(v.size());
        for (size_t i = 0; i < pv.size(); i++) pv[i] = v[i / ROW * ROW + perm(i % ROW)];
        out.f = Packed::from_rows(pv.data(), d0, ROW, ROW);
    }
}

Vec Embed::convs(const float *feats, size_t &t, size_t pad) const {
    size_t f = BINS;
    Vec x = conv3(feats, t, f, 1, c0_, 1, 1, 1, 0, act_);
    x = conv3(x.data(), t, f, c0_.n(), c1_, 2, 2, 0, 0, act_);
    return conv3(x.data(), t, f, c1_.n(), c2_, 1, 2, 0, pad, act_);
}

Vec Embed::convnext(const Vec &rows, size_t t_in) const {
    const size_t t = t_in - 6;
    Vec z(t * ROW);
    par::chunks(t, std::max<size_t>(RB / FW, 1), t * FW * (2 * C3 * pw1_.n() + 49 * C3), [&](size_t, size_t i0, size_t nb) {
        Vec y(nb * ROW);
        const float *wp[49], *xp[49];
        for (size_t i = i0; i < i0 + nb; i++)
            for (size_t f = 0; f < FW; f++) {
                size_t n = 0;
                for (size_t dt = 0; dt < 7; dt++)
                    for (size_t df = f < 3 ? 3 - f : 0; df < std::min<size_t>(7, FW + 3 - f); df++) {
                        wp[n] = &dw_w_[(dt * 7 + df) * C3];
                        xp[n++] = &rows[(i + dt) * ROW + (f + df - 3) * C3];
                    }
                loops().taps(&y[(i - i0) * ROW + f * C3], dw_b_.data(), wp, xp, n, C3);
            }
        Vec h = pw1_.apply(y, nb * FW);
        act_mid_(h);
        Vec zb = pw2_.apply(h, nb * FW);
        add(zb.data(), &rows[(3 + i0) * ROW], zb.size());
        std::copy(zb.begin(), zb.end(), &z[i0 * ROW]);
    });
    return z;
}

} // namespace tinyasrpp
