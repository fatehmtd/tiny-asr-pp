// Kaldi's log-mel filterbank as sherpa-onnx computes it for Zipformer models: 25 ms povey window every 10 ms, no DC
// offset, pre-emphasis 0.97, 512-point power spectrum, 80 mel bins from 20 Hz to 7600 Hz, no dither, snip_edges = false
// (frame i is centred on sample 160 i + 80; samples outside the audio are mirrored).
#pragma once
#include "kernels.h"

namespace tinyasrpp {

constexpr size_t BINS = 80;

class Fbank {
public:
    Fbank();
    static size_t num_frames(size_t samples) { return (samples + 80) / 160; }                            // at the end of the audio
    static size_t num_ready(size_t samples) { return samples < 280 ? 0 : (samples - 280) / 160 + 1; } // while more may come
    // Frames lo..hi (each 80 values) of audio whose samples from `off` on are x[0..n).
    Vec frames(const float *x, size_t n, size_t off, size_t lo, size_t hi) const;

private:
    void frame(const float *x, size_t n, size_t off, size_t i, float *out) const;
    void fft(float *re, float *im) const; // 256 points
    struct Mel { size_t first; Vec w; };
    Vec window_;
    std::vector<Mel> mel_;
    Vec cos_, sin_;
};

} // namespace tinyasrpp
