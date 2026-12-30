// Spoken language identification: tinylid, Whisper's tiny encoder with attention pooling over the model's languages
// (tinylid.bin). It hears the first 30 s.
#pragma once
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "kernels.h"
#include "par.h"

namespace tinyasrpp {

constexpr uint32_t MIN_RATE = 1000, MAX_RATE = 768000; // sample rates

class LanguageId {
public:
    using Codes = std::vector<std::string_view>;
    using Close = std::vector<std::vector<size_t>>; // per language: those that sound like it

    LanguageId(const uint8_t *data, size_t len); // the file
    std::vector<std::string> langs;
    std::unique_ptr<par::Exec> exec; // null: the calling thread only

    // Probabilities of all languages. exact: padded to 30 s as in training; else only the audio there is (faster).
    Vec predict(const float *x, size_t n, uint32_t rate, bool exact) const;
    // The likeliest of the candidates (none: all languages) in 16 kHz audio, by its code there, and its probability.
    std::optional<std::pair<std::string, float>> detect(const float *x, size_t n, const Codes &candidates) const;
    Vec limit(const Vec &probs, const Codes &allowed) const { return limit(langs, close_, probs, allowed); }

    // Moves what the languages outside `allowed` have to the likeliest close one inside, else to "other".
    static Vec limit(const std::vector<std::string> &langs, const Close &close, const Vec &probs, const Codes &allowed);
    static std::optional<std::pair<std::string, float>> pick(const std::vector<std::string> &langs, const Close &close, const Vec &probs, const Codes &candidates);
    // names: per language, the close ones the file gives; all empty: built-in groups.
    static Close close_languages(const std::vector<std::string> &langs, const std::vector<Codes> &names);

private:
    struct Norm { Vec w, b; };
    struct Layer { Norm ln1; Linear qkv, o; Norm ln2; Linear fc1, fc2; };
    Vec log_mel(const Vec &x) const;
    Vec classify(const Vec &mel, size_t frames, size_t heard) const;
    Vec layer(const Vec &x, size_t t, size_t rows, const Layer &l) const;

    Close close_;
    size_t mels_, d_, heads_;
    Packed mel_filters_;
    Vec pos_, pool_;
    float pool_bias_;
    Linear conv1_, conv2_, head_;
    std::vector<Layer> layers_;
    Norm ln_out_, norm_;
};

Vec resample(const float *x, size_t n, uint32_t rate); // to 16 kHz

} // namespace tinyasrpp
