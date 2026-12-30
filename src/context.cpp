#include "context.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include "text.h"
#include "unicode.h"

namespace tinyasrpp {
namespace {
using Ids = ContextGraph::Ids;
using Pieces = ContextGraph::Pieces;
constexpr float DEFAULT_SCORE = 1.3f; // enough for rare words with beam 4 without crowding out the rest
constexpr size_t MAX_PHRASES = 32;

// The tokens that can spell something.
Ids usable(const Pieces &pieces, Ids ids) {
    ids.erase(std::remove_if(ids.begin(), ids.end(), [&](uint32_t id) {
        return id == 0 || id == EOU_TOKEN || id >= pieces.size() || pieces[id].empty() || pieces[id][0] == '<';
    }), ids.end());
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::string lower(std::string_view s) { // letter by letter, without the final sigma rule
    std::string out;
    for (size_t i = 0; i < s.size();) append_lower(out, next_char(s, i));
    return out;
}

std::string title_case(std::string_view s) {
    std::string out;
    bool first = true;
    for (size_t i = 0; i < s.size();) {
        const char32_t c = next_char(s, i);
        const bool space = is_whitespace(c);
        if (first && !space) append_upper(out, c); else append(out, c);
        first = space;
    }
    return out;
}

// Without the marks around a word.
std::string_view clean(std::string_view s) {
    while (!s.empty()) {
        size_t i = 0;
        if (!contains("@#([{\"'«“—–-", next_char(s, i))) break;
        s.remove_prefix(i);
    }
    while (!s.empty()) {
        size_t i = s.size();
        if (is_alphanumeric(prev_char(s, i))) break;
        s = s.substr(0, i);
    }
    return s;
}

bool pronounceable(std::string_view s) {
    size_t letters = 0, digits = 0;
    for (size_t i = 0; i < s.size();) {
        const char32_t c = next_char(s, i);
        if (is_alphabetic(c)) letters++;
        else if (is_numeric(c)) digits++;
        else if (c != '-' && c != '\'' && c != U'’') return false;
    }
    return letters >= 2 && digits <= 2;
}

struct Looks { bool name, camel, acronym; }; // name: a capital inside a sentence
Looks looks(std::string_view s, bool mid_sentence) {
    size_t i = 0, letters = 0;
    bool first_upper = false, has_lower = false, inner_upper = false, later_upper = false, all_upper = false;
    for (bool first = true; i < s.size(); first = false) {
        const char32_t c = next_char(s, i);
        const bool letter = is_alphabetic(c), up = is_uppercase(c);
        letters += letter;
        if (first) {
            first_upper = all_upper = up;
            has_lower = is_lowercase(c);
            continue;
        }
        later_upper = later_upper || up;
        if (!letter) continue;
        if (up) inner_upper = inner_upper || has_lower;
        else {
            all_upper = false;
            has_lower = has_lower || is_lowercase(c);
        }
    }
    return {mid_sentence && first_upper && has_lower, inner_upper || (first_upper && has_lower && later_upper), all_upper && letters >= 3 && letters <= 6};
}

bool ends_sentence(std::string_view raw) {
    size_t i = raw.size();
    return contains(".!?…", prev_char(raw, i));
}
} // namespace

Ids encode_word(const Pieces &pieces, const Ids &allowed, std::string_view word) {
    if (word.empty()) return {};
    const std::string s = "\u2581" + std::string(word);
    struct Best { size_t count = SIZE_MAX; uint64_t sum = 0; size_t from = 0; uint32_t id = 0; }; // the best way to spell s up to here
    std::vector<Best> best(s.size() + 1);
    best[0].count = 0;
    for (size_t pos = 0; pos < s.size(); pos++) {
        const Best b = best[pos];
        if (b.count == SIZE_MAX) continue;
        for (const uint32_t id : allowed) {
            const std::string &p = pieces[id];
            if (s.compare(pos, p.size(), p) != 0) continue;
            Best &to = best[pos + p.size()];
            if (b.count + 1 < to.count || (b.count + 1 == to.count && b.sum + id < to.sum)) to = {b.count + 1, b.sum + id, pos, id};
        }
    }
    Ids out;
    if (best.back().count == SIZE_MAX) return out;
    for (size_t at = s.size(); at > 0; at = best[at].from) out.push_back(best[at].id);
    std::reverse(out.begin(), out.end());
    return out;
}

std::optional<ContextGraph> ContextGraph::from_phrases(const Pieces &pieces, const Ids &allowed, const std::vector<std::string_view> &phrases, float score) {
    const Ids ids = usable(pieces, allowed);
    std::vector<Ids> seqs;
    for (size_t i = 0; i < std::min(phrases.size(), 2 * MAX_PHRASES); i++) {
        const std::string as_is(trim(phrases[i])), low = lower(as_is);
        for (const std::string &v : {as_is, low, title_case(low)}) { // models with capitals: inside a sentence, and at its start
            Ids seq;
            for (const std::string_view w : split_whitespace(v)) {
                const Ids one = encode_word(pieces, ids, w);
                if (one.empty()) { seq.clear(); break; }
                seq.insert(seq.end(), one.begin(), one.end());
            }
            if (seq.size() >= 2 && seq.size() <= 12 && std::find(seqs.begin(), seqs.end(), seq) == seqs.end()) seqs.push_back(std::move(seq));
        }
    }
    if (seqs.empty()) return std::nullopt;
    return ContextGraph(seqs, pieces.size(), score > 0 && std::isfinite(score) ? score : DEFAULT_SCORE);
}

std::optional<ContextGraph> ContextGraph::from_texts(const Pieces &pieces, const Ids &allowed, const std::vector<Source> &sources, float score) {
    const auto phrases = extract_phrases(pieces, allowed, sources, MAX_PHRASES);
    return from_phrases(pieces, allowed, {phrases.begin(), phrases.end()}, score);
}

// At most 2 * MAX_PHRASES * 3 sequences of 12 tokens: the nodes fit 16 bits.
ContextGraph::ContextGraph(const std::vector<Ids> &seqs, size_t vocabulary, float score) : nodes_(1), root_(vocabulary) {
    std::vector<bool> end(1);
    for (const Ids &seq : seqs) {
        size_t cur = 0;
        for (const uint32_t id : seq) {
            if (const uint16_t next = edge(cur, id)) { cur = next; continue; }
            const auto next = static_cast<uint16_t>(nodes_.size());
            auto &e = nodes_[cur].edges;
            e.insert(std::upper_bound(e.begin(), e.end(), std::pair(id, next)), {id, next});
            nodes_.emplace_back();
            end.push_back(false);
            cur = next;
        }
        end[cur] = true;
    }
    for (std::deque<size_t> q{0}; !q.empty(); q.pop_front()) { // breadth first: the shorter suffixes are done
        const size_t u = q.front();
        for (const auto &[id, c] : nodes_[u].edges) {
            (end[c] ? nodes_[c].output : nodes_[c].pending) = nodes_[u].pending + score;
            size_t f = nodes_[u].fail;
            while (f != 0 && !edge(f, id)) f = nodes_[f].fail;
            nodes_[c].fail = u == 0 ? uint16_t{0} : edge(f, id);
            q.push_back(c);
        }
    }
    for (const auto &[id, c] : nodes_[0].edges) if (id < root_.size()) root_[id] = c;
}

uint16_t ContextGraph::edge(size_t node, uint32_t id) const {
    const auto &e = nodes_[node].edges;
    const auto it = std::lower_bound(e.begin(), e.end(), std::pair(id, uint16_t{0}));
    return it != e.end() && it->first == id ? it->second : uint16_t{0};
}

std::pair<uint16_t, float> ContextGraph::step(uint16_t state, uint32_t id) const {
    uint16_t next = 0;
    size_t cur = state;
    while (cur != 0 && !(next = edge(cur, id))) cur = nodes_[cur].fail;
    if (cur == 0) next = id < root_.size() ? root_[id] : uint16_t{0};
    return {next, nodes_[next].pending + nodes_[next].output - nodes_[state].pending};
}

std::vector<std::string> extract_phrases(const Pieces &pieces, const Ids &allowed, const std::vector<ContextGraph::Source> &sources, size_t most) {
    const Ids ids = usable(pieces, allowed);
    struct Candidate { std::string key, shown; float score; };
    std::vector<Candidate> best;
    const auto add = [&](std::string key, std::string shown, float score) {
        const auto it = std::find_if(best.begin(), best.end(), [&](const Candidate &c) { return c.key == key; });
        if (it == best.end()) best.push_back({std::move(key), std::move(shown), score});
        else if (score > it->score) { it->shown = std::move(shown); it->score = score; }
    };
    for (const auto &[text, weight] : sources) {
        const bool title = weight >= 1.8f;
        bool start = true;      // of a sentence
        std::string_view prev;  // a title's word before this one, and its tokens
        size_t prev_n = 0;
        for (const std::string_view raw : split_whitespace(text)) {
            const std::string_view before = std::exchange(prev, {});
            const bool mid_sentence = !std::exchange(start, ends_sentence(raw));
            const std::string_view w = clean(raw);
            const size_t len = char_count(w);
            if (len < 3 || len > 32 || !pronounceable(w)) continue;
            const std::string key = lower(w);
            const Ids tk = encode_word(pieces, ids, key);
            if (tk.empty()) continue;
            const size_t n = tk.size();
            const Looks l = looks(w, mid_sentence);
            // a word of one token is one the model knows; not so a brand in a title
            if (n == 1 ? title && (l.camel || l.acronym) : n <= 8) {
                float rank = 0;
                for (const uint32_t id : tk) rank += static_cast<float>(id);
                rank /= static_cast<float>(n) * static_cast<float>(pieces.size());
                const float ortho = (l.camel ? 1.5f : 0.0f) + (l.name ? 1.0f : 0.0f) + (l.acronym ? 1.2f : 0.0f);
                add(key, std::string(w), weight * (static_cast<float>(n) + rank + ortho));
            }
            if (!title || n > 6) continue;
            if (!before.empty() && prev_n + n >= 3 && prev_n + n <= 9) { // names of two words
                const std::string two = std::string(before) + ' ' + std::string(w);
                add(lower(two), two, weight * (static_cast<float>(prev_n + n) + 1.5f));
            }
            prev = w;
            prev_n = n;
        }
    }
    std::stable_sort(best.begin(), best.end(), [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
    std::vector<std::string> out;
    for (size_t i = 0; i < std::min(best.size(), most); i++) out.push_back(std::move(best[i].shown));
    return out;
}

} // namespace tinyasrpp
