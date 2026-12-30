// A recording: only the full-context pass, piece by piece, fed in chunks. A piece runs from the end of the last one to the
// end of the sentence: a pause where the end-of-turn head says the speaker has finished, or 3 s of silence; at most
// 20 s. A piece cut at 20 s keeps its words up to the last . ? ! (else up to its longest pause) and the rest is decoded
// again with the next. Audio already decoded is dropped, so long recordings take constant memory.
#pragma once
#include <deque>
#include <optional>
#include <vector>
#include "context.h"
#include "models.h"
#include "text.h"

namespace tinyasrpp {

class Transcription {
public:
    Transcription(const Models &m, std::string_view lang, size_t beam) : m_(m), lang_(m.one_lang(lang)), beam_(beam ? beam : DEFAULT_BEAM) {}
    // Favour these phrases, or the rare words of these texts; none: nothing. The last call counts.
    void set_phrases(const std::vector<std::string_view> &phrases, float score) { bias_ = ContextGraph::from_phrases(m_.asr.pieces, m_.asr.output_ids(lang_), phrases, score); }
    void set_texts(const std::vector<ContextGraph::Source> &texts, float score) { bias_ = ContextGraph::from_texts(m_.asr.pieces, m_.asr.output_ids(lang_), texts, score); }
    void push(const float *pcm, size_t n, bool voiced);
    void finish(bool complete);
    std::optional<std::vector<Word>> next(); // nothing: more audio is needed, or that was all
    const LangInfo &lang() const { return m_.asr.langs[lang_]; }
    float duration() const { return static_cast<float>((samples_ + FR - 1) / FR * FR) / static_cast<float>(SR); }
    float position() const { return static_cast<float>(static_cast<int64_t>(open_) * FR) / static_cast<float>(SR); }

private:
    std::optional<std::vector<Word>> next_piece(); // before paragraphs
    size_t frames() const { return base_ + audio_.size() / FR; } // whole ones so far
    const float *audio(size_t f) const { return audio_.data() + (f - base_) * FR; }
    const uint8_t *flags(size_t f) const { return flags_.data() + (f - base_); }
    bool voiced(size_t f) const { return f >= base_ && f < heard_ && *flags(f); }
    void hear(size_t to) { heard_ = std::max(heard_, std::min(to, frames())); }
    std::optional<size_t> speech_from(size_t from);
    void open_at(size_t frame, size_t ctx);

    const Models &m_;
    size_t lang_, beam_;
    Vec audio_;                  // from frame base_ on
    std::vector<uint8_t> flags_; // speech or not, per frame, likewise
    size_t base_ = 0, samples_ = 0;
    size_t heard_ = 0;           // frames whose flags count as known: what the word times can see
    bool eof_ = false, complete_ = false;
    size_t open_ = 0, ctx_ = 0;  // where the next piece starts, and the frames of left context for it
    size_t asked_to_ = 0;        // up to where the end-of-turn head was asked for this piece
    bool ended_ = true;          // the last piece ended a sentence
    double last_end_ = 0;        // of the last word given out (s)
    std::optional<ContextGraph> bias_;
    // with a paragraph model, which reads up to 4 pieces ahead
    Paragrapher paragrapher_;
    std::deque<std::vector<Word>> ahead_;
    bool drained_ = false;       // no more pieces to come
};

} // namespace tinyasrpp
