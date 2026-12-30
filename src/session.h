// Live recognition. A streaming pass (320 ms chunks) over all the audio gives the live text; the open region (after the
// last frozen sentence) is decoded again with full context at every short pause and every 0.32 s of new audio (less
// often on a slow device), with left context before it. A sentence ends when the model's end-of-turn head says the
// speaker has finished (asked at 0.24 s of silence, after a "no" again at 0.48 s), after 3 s of silence anyway, or when
// the full pass writes . ? ! and the next sentence has already started.
#pragma once
#include <optional>
#include <string>
#include <vector>
#include "context.h"
#include "models.h"
#include "text.h"

namespace tinyasrpp {

struct Event {
    enum Kind { Commit, Partial, Eou, Replace } kind;
    std::vector<Word> words, tail; // tail: Partial's words after the open ones
    float at = 0, p = 0;           // Eou
};

class Session {
public:
    // clock: monotonic seconds; null: the system's.
    Session(const Models &m, std::string_view lang, double (*clock)(), size_t beam, bool low_cpu);
    // Favour these phrases, or the rare words of these texts; none: nothing. The last call counts.
    void set_phrases(const std::vector<std::string_view> &phrases, float score) { bias_ = ContextGraph::from_phrases(m_.asr.pieces, m_.asr.output_ids(lang_), phrases, score); }
    void set_texts(const std::vector<ContextGraph::Source> &texts, float score) { bias_ = ContextGraph::from_texts(m_.asr.pieces, m_.asr.output_ids(lang_), texts, score); }
    std::vector<Event> push(const float *x, size_t n, bool voiced);
    std::vector<Event> finish(bool complete);
    const LangInfo &lang() const { return m_.asr.langs[lang_]; }

private:
    using Ends = std::vector<std::pair<double, std::string>>; // time (s) and normalized text of words
    void frame(const float *x, size_t n, bool voiced);
    void display();
    void redecode(bool last);
    void freeze(size_t n, int64_t cut, int64_t ctx);
    void commit();
    void end_sentence();
    void close_last();
    void trim();
    std::optional<float> ask_head(int64_t silence);
    std::vector<Word> out(const std::vector<W> &ws, double from) const;
    std::vector<W> stream_tail() const; // the stream's words after the open ones
    double open_from() const { return static_cast<double>(open0_) / static_cast<double>(SR); }

    const Models &m_;
    size_t lang_, beam_;
    double (*clock_)();
    bool low_cpu_, finished_ = false;
    std::optional<ContextGraph> bias_;
    std::vector<Event> ev_;

    // audio, in whole frames from sample aud0_ on
    Vec pending_, aud_;
    bool pending_voiced_ = false;
    std::vector<uint8_t> flags_; // speech or not; the newest frame's comes last of all
    int64_t aud0_ = 0, pos_ = 0; // pos_: samples so far
    int64_t quiet_ = 0;          // frames of silence at the end

    Stream stream_;
    std::vector<Token> heard_;   // the stream's tokens for the kept audio
    size_t decoded_ = 0;         // how many of them there were at the last full pass
    bool skip_stream_ = false;   // too slow for both passes
    double stream_secs_ = 0;
    int64_t stream_aud_ = 0;

    // the open region
    int64_t open0_ = 0, ctx_ = 0; // its first sample, and the left context for it
    std::vector<W> open_, sure_;  // sure_: those of open_ that the full pass before wrote too
    size_t open_speech_ = 0;      // frames of speech the last full pass that wrote words had
    int64_t full_at_ = 0, dec_len_ = 0; // where the last full pass ended; how much it decoded
    bool dirty_ = false;          // new speech since
    double gap_ = 0;              // samples to wait after it
    Ends ends_, prev_ends_;       // sentence ends the last full pass wrote, and the one before it

    // what was frozen
    std::vector<std::vector<Word>> committed_; // all of it, for a paragraph model
    double last_end_ = 0;         // end of its last word (s)
    bool ended_ = true;           // it ended a sentence
    Ends last_frozen_;            // its last three words

    // the turn
    bool spoke_ = false, over_ = false, unfinished_ = false; // over_: the head said so at 0.24 s; unfinished_: it said no
    int64_t turn0_ = 0;
    std::string shown_;           // the last Partial's text
};

} // namespace tinyasrpp
