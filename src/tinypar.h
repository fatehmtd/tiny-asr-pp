// Paragraphs and line breaks: tinypar, a small transformer over whole sentences (.tpar, all languages). It says for each
// sentence whether a new line or paragraph starts before it, given the sentences around.
#pragma once
#include <array>
#include <string>
#include <vector>
#include "kernels.h"
#include "text.h"

namespace tinyasrpp {

constexpr size_t MIN_PARA_CHARS = 300; // a text shorter than this gets no breaks

class TinyPar {
public:
    TinyPar(const uint8_t *data, size_t len); // the file
    // A whole text with "\n" and "\n\n" words where breaks go. Pieces may be cut anywhere.
    std::vector<Word> format(const std::vector<std::vector<Word>> &pieces, const std::string &lang) const;

private:
    friend class Paragrapher;
    struct Norm { Vec w, b; };
    struct Layer { Linear qkv, out, ff1, ff2; Norm n1, n2; };
    // P(nothing, new line, new paragraph) before each sentence; at most 64 of them count by their place
    std::vector<std::array<float, 3>> predict(const std::vector<std::string> &sentences, const std::string &lang) const;
    void embed(const std::u32string &text, float *out) const;

    std::vector<std::string> langs_;
    float tau_paragraph_, tau_line_; // probabilities that make a break
    std::vector<uint8_t> emb_;       // int4, a scale per row
    Vec emb_scale_, lang_emb_, pos_;
    Linear in_, head1_, head2_;
    Norm in_norm_, head_norm_;
    std::vector<Layer> layers_;
};

// The same for a text that comes piece by piece.
class Paragrapher {
public:
    // The piece with its breaks. ahead: the sentences after it, as far as they are known.
    std::vector<Word> format(const TinyPar &model, const std::vector<Word> &piece, const std::vector<std::string> &ahead, const std::string &lang);
    // Whether `format` would ask the model about this piece. If not, `ahead` makes no difference.
    bool needs_ahead(const std::vector<Word> &piece) const;

private:
    std::vector<std::string> before_; // sentences given out
    size_t sentences_ = 0, chars_ = 0; // of the current paragraph
    size_t total_ = 0;                 // characters so far
    bool ended_ = true;                // the last piece ended a sentence
};

std::vector<std::vector<Word>> split_sentences(const std::vector<Word> &words); // after . ? ! and the like
std::vector<std::string> sentence_texts(const std::vector<Word> &words);        // their texts

} // namespace tinyasrpp
