#include "fbank.h"
#include <cmath>
#include <numeric>
#include <utility>
#include "par.h"

namespace tinyasrpp {
namespace {
constexpr size_t LEN = 400, FFT = 512, H = FFT / 2;
constexpr double PI = 3.14159265358979323846;
double mel_scale(double f) { return 1127.0 * std::log(1.0 + f / 700.0); }
} // namespace

Fbank::Fbank() {
    for (size_t i = 0; i < LEN; i++)
        window_.push_back(static_cast<float>(std::pow(0.5 - 0.5 * std::cos(2.0 * PI * static_cast<double>(i) / static_cast<double>(LEN - 1)), 0.85)));
    const double lo = mel_scale(20.0), hi = mel_scale(8000.0 - 400.0), delta = (hi - lo) / static_cast<double>(BINS + 1);
    for (size_t b = 0; b < BINS; b++) {
        const auto at = [&](size_t j) { return lo + static_cast<double>(j) * delta; };
        const double l = at(b), c = at(b + 1), r = at(b + 2);
        Mel m{0, {}};
        for (size_t i = 0; i < H; i++) {
            const double v = mel_scale(static_cast<double>(i) * 16000.0 / static_cast<double>(FFT));
            if (v > l && v < r) {
                if (m.w.empty()) m.first = i;
                m.w.push_back(static_cast<float>(v <= c ? (v - l) / (c - l) : (r - v) / (r - c)));
            }
        }
        mel_.push_back(std::move(m));
    }
    for (size_t k = 0; k < H; k++) {
        const double a = -2.0 * PI * static_cast<double>(k) / static_cast<double>(FFT);
        cos_.push_back(static_cast<float>(std::cos(a)));
        sin_.push_back(static_cast<float>(std::sin(a)));
    }
}

void Fbank::frame(const float *x, size_t len, size_t off, size_t i, float *out) const {
    const auto n = static_cast<ptrdiff_t>(off + len), o = static_cast<ptrdiff_t>(off);
    const ptrdiff_t start = static_cast<ptrdiff_t>(i * 160) + 80 - static_cast<ptrdiff_t>(LEN / 2);
    float w[LEN];
    for (size_t j = 0; j < LEN; j++) {
        ptrdiff_t s = start + static_cast<ptrdiff_t>(j);
        while (s < 0 || s >= n) s = s < 0 ? -s - 1 : 2 * n - 1 - s;
        w[j] = x[s - o];
    }
    float sum = 0;
    for (float v : w) sum += v;
    const float mean = sum / static_cast<float>(LEN);
    for (float &v : w) v -= mean;
    for (size_t j = LEN - 1; j > 0; j--) w[j] -= 0.97f * w[j - 1];
    w[0] -= 0.97f * w[0];
    // a real 512-point FFT as a complex 256-point one: even samples in re, odd ones in im
    float re[H] = {}, im[H] = {}, pow[H];
    for (size_t k = 0; k < LEN / 2; k++) {
        re[k] = w[2 * k] * window_[2 * k];
        im[k] = w[2 * k + 1] * window_[2 * k + 1];
    }
    fft(re, im);
    const float x0 = re[0] + im[0];
    pow[0] = x0 * x0;
    for (size_t k = 1; k < H / 2; k++) {
        const size_t nk = H - k;
        const float er = 0.5f * (re[k] + re[nk]), ei = 0.5f * (im[k] - im[nk]);
        const float odr = 0.5f * (im[k] + im[nk]), odi = 0.5f * (re[nk] - re[k]);
        const float c = cos_[k], s = sin_[k];
        const float tr = odr * c - odi * s, ti = odr * s + odi * c;
        const float ar = er + tr, ai = ei + ti, br = er - tr, bi = ti - ei;
        pow[k] = ar * ar + ai * ai;
        pow[nk] = br * br + bi * bi;
    }
    pow[H / 2] = re[H / 2] * re[H / 2] + im[H / 2] * im[H / 2];
    for (size_t b = 0; b < BINS; b++) {
        const Mel &m = mel_[b];
        float e = 0;
        for (size_t j = 0; j < m.w.size(); j++) e += m.w[j] * pow[m.first + j];
        out[b] = std::log(e > 1.1920929e-7f ? e : 1.1920929e-7f);
    }
}

Vec Fbank::frames(const float *x, size_t n, size_t off, size_t lo, size_t hi) const {
    Vec out((hi - lo) * BINS);
    par::chunks(hi - lo, 64, (hi - lo) * 10000, [&](size_t, size_t a, size_t c) {
        for (size_t j = a; j < a + c; j++) frame(x, n, off, lo + j, &out[j * BINS]);
    });
    return out;
}

void Fbank::fft(float *re, float *im) const {
    for (size_t i = 1, j = 0; i < H; i++) {
        size_t bit = H >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (size_t len = 2; len <= H; len <<= 1)
        for (size_t s = 0; s < H; s += len)
            for (size_t k = 0; k < len / 2; k++) {
                const float c = cos_[k * (FFT / len)], d = sin_[k * (FFT / len)];
                const size_t a = s + k, b = a + len / 2;
                const float xr = re[b] * c - im[b] * d, xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
}

} // namespace tinyasrpp
