// What a loaded model is to sessions and files.
#pragma once
#include <string>
#include <vector>
#include "model.h"
#include "par.h"
#include "tinypar.h"

namespace tinyasrpp {

constexpr int64_t SR = 16000;  // sample rate
constexpr int64_t FR = 640;    // samples of a 40 ms frame: the unit of all cuts and speech flags
constexpr int64_t PAD = 6;     // frames of silence the end-of-turn head is asked after (0.24 s)
constexpr int64_t CAP = 20 * SR; // decoded length that forces a cut
constexpr size_t TAIL = 12800; // silence after the audio of a full pass: the model writes the last word only after some
constexpr size_t DEFAULT_BEAM = 4;

struct Models {
    Model asr;
    std::optional<TinyPar> para; // breaks between paragraphs, if the host wants them
    std::unique_ptr<par::Exec> exec; // null: the calling thread only
    explicit Models(Tensors w) : asr(std::move(w)) {}
    size_t one_lang(std::string_view lang) const; // its place among the model's languages; an Error says what to do
    // P(the speaker has finished) at the end of this audio
    std::optional<float> eou(const Vec &turn, size_t lang) const;
};

// What a full pass sees of frames whose first is `a`: silence before the first speech cut to 1 s, pauses over 1.6 s to
// 0.8 + 0.8 s, and 0.8 s of silence after.
struct Compressed { Vec x; std::vector<int64_t> map; }; // map: the original frame of each one kept
Compressed compress(const float *x, const uint8_t *voiced, size_t frames, int64_t a);

} // namespace tinyasrpp
