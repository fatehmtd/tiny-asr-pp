// Biasing toward words and phrases during beam search: an Aho-Corasick automaton over the model's tokens. Every token
// along a phrase adds `score` to the log-probability, and what a phrase that was not finished got is taken back.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tinyasrpp {

class ContextGraph {
public:
    using Pieces = std::vector<std::string>; // the model's vocabulary
    using Ids = std::vector<uint32_t>;       // of tokens
    using Source = std::pair<std::string_view, float>; // a text and how much its words count

    // allowed: what the language may write. score <= 0: the default. Nothing if no phrase has two tokens or more.
    static std::optional<ContextGraph> from_phrases(const Pieces &pieces, const Ids &allowed, const std::vector<std::string_view> &phrases, float score);
    // The same for the rare words and names in these texts.
    static std::optional<ContextGraph> from_texts(const Pieces &pieces, const Ids &allowed, const std::vector<Source> &sources, float score);
    ContextGraph(const std::vector<Ids> &seqs, size_t vocabulary, float score);

    std::pair<uint16_t, float> step(uint16_t state, uint32_t id) const; // the state after a token, and what that adds to the score
    float delta(uint16_t state, uint32_t id) const { return step(state, id).second; }
    float finalize(uint16_t state) const { return -nodes_[state].pending; } // taken back at the end of the audio

private:
    struct Node {
        std::vector<std::pair<uint32_t, uint16_t>> edges; // token and node, sorted
        uint16_t fail = 0;
        float pending = 0; // given since the last finished phrase; 0 at the root and at a phrase's end
        float output = 0;  // kept from here on: at a phrase's end
    };
    uint16_t edge(size_t node, uint32_t id) const; // 0: none
    std::vector<Node> nodes_;
    std::vector<uint16_t> root_; // the root's edges by token
};

// The words of the texts that the model is likely to get wrong, best first; for titles, pairs of words too.
std::vector<std::string> extract_phrases(const ContextGraph::Pieces &pieces, const ContextGraph::Ids &allowed, const std::vector<ContextGraph::Source> &sources, size_t most);
// The fewest tokens that spell the word, of those the most frequent (the lowest ids); empty if it cannot be spelled.
ContextGraph::Ids encode_word(const ContextGraph::Pieces &pieces, const ContextGraph::Ids &allowed, std::string_view word);

} // namespace tinyasrpp
