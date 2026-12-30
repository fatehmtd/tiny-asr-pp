// The recognizer: a causal Zipformer2 or Zapformer encoder, a stateless or hybrid (LSTM) decoder, a joiner with or without
// token durations (TDT, RNN-T), and the end-of-turn head. The same weights run with full context (`encode_audio`) and in
// chunks (`Stream`). Activations are row-major, time x channels.
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include "fbank.h"
#include "kernels.h"
#include "tensors.h"

namespace tinyasrpp {

class ContextGraph; // biasing, context.h

// A recognized token: vocabulary id, encoder frame (40 ms), log-probability.
struct Token { uint32_t id; uint32_t frame; float logp; };

enum class Units { Word, Char, Khmer }; // how a word is cut into timed units

// A language of the model and how its text is written, all from the model file.
struct LangInfo {
    std::string code;
    char32_t full_stop = '.';                          // what a sentence gets when the model wrote none
    std::optional<std::pair<char32_t, char32_t>> quotes; // what the model's « » are shown as
    std::string own;                                   // shared letters only this language may write
    Units units = Units::Word;
    std::string ends;                                  // marks that end a sentence besides . ? !
    std::string trim;                                  // marks dropped before an added full stop besides , ; :
};

// Decoder state: the token history, the LSTM's state and the projected output.
struct Decoding {
    std::vector<uint32_t> ctx;
    Vec out, h, c;
    size_t lang = 0;
    size_t skip = 0; // TDT: frames of the next chunk already jumped over
    size_t run = 0;  // TDT: zero-duration tokens in a row on the current frame
};

struct Encoded { Vec x; size_t frames = 0; }; // frames at 25 Hz x encoder width

struct LayerState { Vec key, nonlin, val1, val2, conv1, conv2; };
using States = std::vector<std::vector<LayerState>>; // per stack, per layer

class Model {
public:
    explicit Model(Tensors w);
    ~Model();
    Model(Model &&) noexcept;

    std::vector<std::string> pieces;
    std::vector<LangInfo> langs;
    float vad_on = 0.5f, vad_off = 0.35f;
    size_t chunk = 0, left = 0; // streaming: frames at 50 Hz

    const std::vector<uint32_t> &output_ids(size_t lang) const; // the tokens it may write
    bool has_head() const;
    // Encoder output of a whole segment; nothing if it is too short.
    std::optional<Encoded> encode_audio(const Vec &audio, size_t lang) const;
    // Its tokens: beam search, or greedy for beam 1.
    std::vector<Token> search(const Encoded &e, size_t lang, size_t beam, const ContextGraph *ctx) const;
    // P(the speaker has finished) at its end; nothing without the head.
    std::optional<float> finished(const Encoded &e, size_t lang) const;

private:
    friend class Stream;
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Live recognition in chunks; greedy.
class Stream {
public:
    Stream(const Model &m, size_t lang);
    std::vector<Token> accept(const float *x, size_t n); // the tokens of the chunks this completed

private:
    std::vector<Token> run_chunk(const float *feats);
    const Model &m_;
    size_t lang_;
    Fbank fb_;
    Vec audio_, feats_;               // what the next frames and chunks read, from sample audio0_ and frame feat0_ on
    size_t audio0_ = 0, feat0_ = 0, nfeat_ = 0, chunks_ = 0, processed_ = 0;
    Vec embed_cache_, window_; // window_: Zapformer's features
    States states_;
    Decoding dec_;
};

} // namespace tinyasrpp
