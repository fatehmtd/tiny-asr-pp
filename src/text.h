// Words out of tokens, and the text touches: sentence ends, capitals, paired quotes, word times.
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "model.h"

namespace tinyasrpp {

constexpr uint32_t EOU_TOKEN = 12; // the model's end-of-utterance token: not text

// What the host gets. join: written without a space before it.
struct Word { std::string text; float start, end; bool join; float confidence; };

// A word while it is being worked on.
struct W {
    std::string w;
    double t = 0, te = 0, tw = 0;              // times (s) of the first, the last, and the last token with a letter or digit
    float lp = 0;                              // log-probability of the last token
    std::vector<std::pair<size_t, double>> ts; // each token's byte offset in w and time
    bool join = false;
    float logp_sum = 0;                        // of all its tokens, for the confidence
    size_t tokens = 0;
};

std::vector<W> words(const std::vector<std::string> &pieces, const std::vector<Token> &tk, double t0);
// Words cut into the language's timed units (Chinese characters, Khmer syllables).
std::vector<W> units(std::vector<W> ws, Units mode);
// Start and end of each word (s) from its emission times. voiced(frame): 1, 0, or -1 when not known.
std::vector<std::pair<float, float>> spans(const std::vector<W> &ws, double from, const std::function<int(int64_t)> &voiced);
std::optional<size_t> longest_pause(const std::vector<W> &ws); // the word before it
// The word was decoded from audio that stops at t (s): its last emission came early.
void heard_until(W &w, double t);
// The words for the host, timed after `from` (s).
std::vector<Word> finish_words(const std::vector<W> &ws, const LangInfo &lang, double from, const std::function<int(int64_t)> &voiced);

// The marks of languages whose model files should declare them but do not (docs/end-marks.md). For no others.
void own_marks(LangInfo &lang);
bool is_end(std::string_view w, const LangInfo &lang); // ends a sentence, perhaps with a closing quote after it
std::string_view trim_trail(std::string_view w, const LangInfo &lang); // without trailing , ; : and dashes
std::string with_full_stop(std::string_view w, const LangInfo &lang);
std::string cap(const std::string &w); // the first letter in upper case
std::string norm(std::string_view w);  // lower case, letters and digits only
std::vector<W> balance_quotes(std::vector<W> ws);

// The last word of audio that stops: whether the end-of-turn head may still close it, and closed with a full stop or "...".
bool open_end(const std::string &w, const LangInfo &lang);
std::string close(const std::string &w, bool finished, const LangInfo &lang);

} // namespace tinyasrpp
