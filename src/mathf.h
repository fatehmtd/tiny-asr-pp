// exp and ln without branches or library calls, so that loops over them vectorize. `static`: the files built for one
// x86 level each keep their own copy, and none of them reaches code that runs on older CPUs.
#pragma once
#include <cstdint>
#include <cstring>

namespace tinyasrpp {

static inline uint32_t bits_of(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
static inline float float_of(uint32_t b) { float x; std::memcpy(&x, &b, 4); return x; }

// 2^x = 2^i * 2^f with a degree-5 polynomial. Upstream's coefficients: relative error up to 1e-4 (it says 2e-7).
static inline float exp_f(float x) {
    float t = x * 1.44269504088896340736f;
    t = t < -126.0f ? -126.0f : t;
    t = t > 126.0f ? 126.0f : t;
    // floor: rounded by adding and taking away 1.5 * 2^23, one less if that rounded up
    const float r = (t + 12582912.0f) - 12582912.0f;
    const float i = r > t ? r - 1.0f : r;
    const float f = t - i;
    const float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.05550411f + f * (0.009618129f + f * 0.001333355f))));
    // the exponent i + 127 read off the mantissa of i + 127 + 2^23
    return float_of((bits_of(i + 127.0f + 8388608.0f) - 0x4b000000u) << 23) * p;
}

// x > 0 (normal): x = m 2^e, ln m = 2 atanh((m - 1) / (m + 1)) as an odd series.
static inline float ln_f(float x) {
    const uint32_t b = bits_of(x);
    const uint32_t d = b - 0x3f3504f3u;
    const int32_t e = static_cast<int32_t>(d >> 23) - ((d & 0x80000000u) ? 512 : 0); // arithmetic shift
    const float m = float_of(b - (static_cast<uint32_t>(e) << 23));
    const float s = (m - 1.0f) / (m + 1.0f);
    const float z = s * s;
    const float p = 2.0f + z * (0.6666667f + z * (0.4f + z * (0.2857143f + z * (0.2222222f + z * 0.1818182f))));
    return static_cast<float>(e) * 0.693147180559945309417f + s * p;
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + exp_f(-x)); }
static inline float tanh_f(float x) { return 1.0f - 2.0f / (exp_f(2.0f * x) + 1.0f); }
// log(1 + e^x)
static inline float softplus(float x) { return (x > 0.0f ? x : 0.0f) + ln_f(1.0f + exp_f(float_of(bits_of(x) | 0x80000000u))); }

// Abramowitz and Stegun 7.1.26 for erf
static inline float gelu_f(float x) {
    const float z = x * 0.707106781186547524401f, t = 1.0f / (1.0f + 0.3275911f * (z < 0.0f ? -z : z));
    const float p = t * (0.2548296f + t * (-0.28449674f + t * (1.4214137f + t * (-1.453152f + t * 1.0614054f))));
    const float erf = 1.0f - p * exp_f(-z * z);
    return 0.5f * x * (1.0f + (z < 0.0f ? -erf : erf));
}

} // namespace tinyasrpp
