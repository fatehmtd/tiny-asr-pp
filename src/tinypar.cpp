#include "tinypar.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include "layers.h"
#include "unicode.h"

namespace tinyasrpp {
namespace {
constexpr size_t BUCKETS = 8192, EMB = 64, LANG = 16, SCALARS = 15, IN = 3 * EMB + SCALARS + LANG;
constexpr size_t D = 160, HEADS = 4, DH = D / HEADS, FFN = 320, LAYERS = 4, MAX_POS = 64;
constexpr size_t MIN_SENTENCES = 2, MIN_CHARS = 180; // of a paragraph before another may start
constexpr size_t LONG = 8;                           // sentences after which a weaker sign (WEAK) starts one
constexpr float WEAK = 0.22f, BALANCED = 0.5f;       // BALANCED: the file's threshold splits twice too often

// ---- the file: "TPAR4\0\0\0", the length of a JSON header, the header, the tensors in its order

[[noreturn]] void bad() { throw Error("paragraph model: corrupted, or not a TPAR4 file"); }

// What follows "key": in s.
std::string_view field(std::string_view s, const char *key) {
    const std::string k = '"' + std::string(key) + "\":";
    const size_t at = s.find(k);
    if (at == s.npos) bad();
    return s.substr(at + k.size());
}
// The text between the first a and the next b.
std::string_view between(std::string_view s, char a, char b) {
    const size_t i = s.find(a), j = i == s.npos ? i : s.find(b, i + 1);
    if (j == s.npos) bad();
    return s.substr(i + 1, j - i - 1);
}
size_t number(std::string_view s) {
    size_t i = std::min(s.find_first_not_of(" \t\r\n"), s.size()), v = 0;
    const size_t first = i;
    for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; i++) {
        if (v > 100000000) bad();
        v = v * 10 + static_cast<size_t>(s[i] - '0');
    }
    if (i == first) bad();
    return v;
}
float threshold(std::string_view header, const char *key) {
    std::istringstream in{std::string(field(header, key).substr(0, 32))};
    in.imbue(std::locale::classic());
    float v = 0;
    if (!(in >> v) || !std::isfinite(v)) bad();
    return std::min(std::max(v, 0.05f), 0.95f);
}

// ---- sentences and their features

bool is_cjk(char32_t c) { return (c >= 0x3040 && c <= 0x30ff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff) || (c >= 0xac00 && c <= 0xd7af); }

std::u32string chars(std::string_view s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) out += next_char(s, i);
    return out;
}
std::string utf8(std::u32string_view s) {
    std::string out;
    for (const char32_t c : s) append(out, c);
    return out;
}
std::u32string lower(const std::u32string &s) { return chars(to_lowercase(trim(utf8(s)))); }

size_t bucket(std::string_view s) { // FNV-1a
    uint32_t h = 2166136261u;
    for (const char c : s) h = (h ^ static_cast<unsigned char>(c)) * 16777619u;
    return h % BUCKETS;
}

using Set = std::set<std::u32string>;
Set grams(const std::u32string &sentence) {
    const std::u32string s = lower(sentence).substr(0, 220);
    const size_t n = std::any_of(s.begin(), s.end(), is_cjk) ? 2 : 4;
    Set out;
    if (s.size() < n && !s.empty()) out.insert(s);
    for (size_t i = 0; i + n <= s.size(); i++) out.insert(s.substr(i, n));
    return out;
}
Set long_words(std::string_view sentence) { // of 3 letters and more
    Set out;
    std::u32string cur;
    for (const char32_t c : chars(to_lowercase(sentence)) + U' ') {
        if (is_alphanumeric(c) || c == '_') { cur += c; continue; }
        if (cur.size() >= 3) out.insert(cur);
        cur.clear();
    }
    return out;
}
float overlap(const Set &a, const Set &b) { // intersection over union
    if (a.empty() || b.empty()) return 0;
    const auto common = static_cast<size_t>(std::count_if(a.begin(), a.end(), [&](const std::u32string &x) { return b.count(x) != 0; }));
    return static_cast<float>(common) / static_cast<float>(a.size() + b.size() - common);
}

bool is_break(const Word &w) { return w.text == "\n" || w.text == "\n\n"; }

bool ends_sentence(std::string_view s) {
    size_t i = s.size();
    char32_t c = 0;
    while (i > 0 && contains("\"'»”)]", c = prev_char(s, i))) s = s.substr(0, i);
    if (s.empty() || (s.size() >= 3 && s.substr(s.size() - 3) == "...")) return false;
    return contains(".!?。？！؟।॥។៕။።։۔།", c);
}
bool starts_lower(std::string_view s) { // its first letter
    for (size_t i = 0; i < s.size();) {
        const char32_t c = next_char(s, i);
        if (is_alphabetic(c)) return is_lowercase(c);
    }
    return false;
}
std::string join(const std::vector<Word> &ws) {
    std::string out;
    for (const Word &w : ws) {
        if (!w.join && !out.empty()) out += ' ';
        out += w.text;
    }
    return out;
}

// The sentence, on a new line or in a new paragraph (lines: 1 or 2; 0: neither).
void put(std::vector<Word> &out, std::vector<Word> sentence, int lines) {
    if (lines) {
        out.push_back({std::string(static_cast<size_t>(lines), '\n'), sentence[0].start, sentence[0].start, true, 1.0f});
        sentence[0].join = true;
    }
    std::move(sentence.begin(), sentence.end(), std::back_inserter(out));
}

// As upstream computes them here (kernels.h has other versions): sums in order, GELU's tanh approximation.
void norm(const float *x, const Vec &w, const Vec &b, float *out) {
    const size_t d = w.size();
    const float inv_d = 1.0f / static_cast<float>(d);
    float mean = 0, var = 0;
    for (size_t i = 0; i < d; i++) mean += x[i];
    mean *= inv_d;
    for (size_t i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    const float inv = 1.0f / std::sqrt(var * inv_d + 1e-5f);
    for (size_t i = 0; i < d; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}
float gelu(float x) { return 0.5f * x * (1.0f + tanh_f(0.7978845608f * (x + 0.044715f * x * x * x))); }
} // namespace

std::vector<std::vector<Word>> split_sentences(const std::vector<Word> &words) {
    std::vector<std::vector<Word>> out;
    bool open = false;
    for (const Word &w : words) {
        if (is_break(w)) continue;
        // not before a small letter: "e.g. this"
        if (!open || (ends_sentence(out.back().back().text) && !starts_lower(w.text))) out.emplace_back();
        open = true;
        out.back().push_back(w);
    }
    return out;
}

std::vector<std::string> sentence_texts(const std::vector<Word> &words) {
    std::vector<std::string> out;
    for (const auto &s : split_sentences(words)) if (std::string t = join(s); !t.empty()) out.push_back(std::move(t));
    return out;
}

TinyPar::TinyPar(const uint8_t *data, size_t len) {
    if (len < 12 || std::memcmp(data, "TPAR4\0\0", 8) != 0) bad();
    size_t pos = 12;
    const auto take = [&](size_t n) {
        if (n > len - pos) bad();
        pos += n;
        return data + pos - n;
    };
    const size_t header_len = le(data + 8, 4);
    const std::string_view header(reinterpret_cast<const char *>(take(header_len)), header_len);
    if (!valid_utf8(header)) bad();
    const std::string_view list = between(field(header, "lang_list"), '[', ']');
    for (size_t a = 0; (a = list.find('"', a)) != list.npos;) {
        const std::string_view code = between(list.substr(a), '"', '"');
        langs_.emplace_back(code);
        a += code.size() + 2;
    }
    if (langs_.empty()) bad();
    tau_paragraph_ = std::max(threshold(header, "tau_pp"), BALANCED);
    tau_line_ = threshold(header, "tau_nl");

    const auto values = [&](const uint8_t *p, size_t n) { // 16-bit floats
        Vec v(n);
        for (size_t i = 0; i < n; i++) if (!std::isfinite(v[i] = half(le(p + 2 * i, 2)))) bad();
        return v;
    };
    std::map<std::string, Vec> tensors;
    std::string_view rest = field(header, "tensors");
    while (rest.find('{') != rest.npos) {
        const std::string_view t = between(rest, '{', '}');
        rest = rest.substr(static_cast<size_t>(t.data() - rest.data()) + t.size() + 1);
        const std::string name(between(field(t, "name"), '"', '"'));
        uint64_t n = 1;
        for (std::string_view shape = between(field(t, "shape"), '[', ']');;) {
            n *= number(shape);
            if (n == 0 || n > 2000000) bad();
            const size_t comma = shape.find(',');
            if (comma == shape.npos) break;
            shape = shape.substr(comma + 1);
        }
        const auto count = static_cast<size_t>(n);
        if (between(field(t, "dtype"), '"', '"') != "q4g64") { // 16-bit floats
            if (number(field(t, "n_bytes")) != 2 * count) bad();
            tensors[name] = values(take(2 * count), count);
            continue;
        }
        const size_t packed = number(field(t, "n_packed")), scales = number(field(t, "n_scales"));
        if (packed < par::div_ceil(count, 2) || scales % 2 != 0 || scales / 2 < par::div_ceil(count, 64)) bad();
        const uint8_t *q = take(packed);
        Vec scale = values(take(scales), scales / 2);
        if (name == "emb.weight") { // stays int4: 256 KB
            if (count != BUCKETS * EMB) bad();
            emb_.assign(q, q + packed);
            emb_scale_ = std::move(scale);
            continue;
        }
        Vec &v = tensors[name];
        v.resize(count);
        for (size_t i = 0; i < count; i++) v[i] = static_cast<float>((i % 2 ? q[i / 2] >> 4 : q[i / 2] & 15) - 8) * scale[i / 64];
    }
    if (emb_.empty()) bad();

    const auto vec = [&](const std::string &name, size_t n) {
        const auto it = tensors.find(name);
        if (it == tensors.end() || it->second.size() != n) bad();
        return std::move(it->second);
    };
    const auto linear = [&](const std::string &name, size_t n, size_t k, const char *sep = ".") {
        Linear l;
        l.f = Packed::from_rows(vec(name + sep + "weight", n * k).data(), n, k, k);
        l.b = vec(name + sep + "bias", n);
        return l;
    };
    const auto norm = [&](const std::string &name, size_t n) { return Norm{vec(name + ".weight", n), vec(name + ".bias", n)}; };
    lang_emb_ = vec("lang_emb.weight", langs_.size() * LANG);
    in_ = linear("in_proj.0", D, IN);
    in_norm_ = norm("in_proj.1", D);
    pos_ = vec("pos_emb.weight", MAX_POS * D);
    for (size_t i = 0; i < LAYERS; i++) {
        const std::string p = "encoder.layers." + std::to_string(i) + ".";
        layers_.push_back({linear(p + "self_attn.in_proj", 3 * D, D, "_"), linear(p + "self_attn.out_proj", D, D), linear(p + "linear1", FFN, D),
                           linear(p + "linear2", D, FFN), norm(p + "norm1", D), norm(p + "norm2", D)});
    }
    head_norm_ = norm("head.0", 2 * D);
    head1_ = linear("head.1", D, 2 * D);
    head2_ = linear("head.3", 3, D);
}

// The mean of the text's 3-grams (2-grams with CJK).
void TinyPar::embed(const std::u32string &text, float *out) const {
    const std::u32string s = U' ' + lower(text) + U' ';
    const size_t n = std::any_of(s.begin(), s.end(), is_cjk) ? 2 : 3;
    size_t count = 0;
    const auto add = [&](std::u32string_view gram) {
        const size_t b = bucket(utf8(gram));
        for (size_t j = 0; j < EMB; j++) out[j] += static_cast<float>((j % 2 ? emb_[(b * EMB + j) / 2] >> 4 : emb_[(b * EMB + j) / 2] & 15) - 8) * emb_scale_[b];
        count++;
    };
    if (s.size() < n) add(s);
    for (size_t i = 0; i + n <= s.size(); i++) add(std::u32string_view(s).substr(i, n));
    const float inv = 1.0f / static_cast<float>(count);
    for (size_t j = 0; j < EMB; j++) out[j] *= inv;
}

std::vector<std::array<float, 3>> TinyPar::predict(const std::vector<std::string> &sentences, const std::string &code) const {
    const size_t n = sentences.size();
    size_t lang = 0; // unknown
    for (size_t i = langs_.size(); i-- > 0;) if (same_code(langs_[i], base_code(code))) lang = i;

    std::vector<Set> sets, words;
    Vec x(n * IN);
    for (size_t i = 0; i < n; i++) {
        const std::string &s = sentences[i];
        const std::u32string c = chars(s);
        sets.push_back(grams(c));
        words.push_back(long_words(s));
        float *f = &x[i * IN];
        embed(c.substr(0, 24), f);
        embed(c.substr(0, 220), f + EMB);
        embed(c.substr(c.size() > 20 ? c.size() - 20 : 0), f + 2 * EMB);
        const char32_t first = c.empty() ? U' ' : c.front(), last = c.empty() ? U' ' : c.back();
        f += 3 * EMB;
        f[0] = std::log(1.0f + static_cast<float>(c.size())) / 5.0f;
        f[1] = std::log(1.0f + static_cast<float>(split_whitespace(s).size())) / 4.0f;
        f[2] = contains("?؟？", last);
        f[3] = contains("!！", last);
        f[4] = last == ':';
        f[5] = last == U'…' || (s.size() >= 3 && s.compare(s.size() - 3, 3, "...") == 0);
        f[6] = std::any_of(s.begin(), s.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
        f[7] = contains("\"'«“—-", first);
        Set seen; // how much it shares with the one, two and three sentences before
        for (size_t k = 1; k <= 3 && i > 0; k++) {
            if (k <= i) seen.insert(sets[i - k].begin(), sets[i - k].end());
            f[7 + k] = overlap(seen, sets[i]);
        }
        if (i > 0) { // and the one before with it
            f[11 - static_cast<ptrdiff_t>(IN)] = f[8];
            f[12] = overlap(words[i - 1], words[i]);
        }
        // f[13], f[14]: the pause before it; upstream leaves them out too
        std::copy_n(&lang_emb_[lang * LANG], LANG, f + SCALARS);
    }

    const Vec in = in_.apply(x, n);
    Vec h(n * D), t(n * D);
    for (size_t i = 0; i < n; i++) {
        norm(&in[i * D], in_norm_.w, in_norm_.b, &h[i * D]);
        const float *p = &pos_[std::min(i, MAX_POS - 1) * D];
        for (size_t d = 0; d < D; d++) h[i * D + d] = gelu(h[i * D + d]) + p[d];
    }
    const auto normed = [&](const Norm &w) -> const Vec & {
        for (size_t i = 0; i < n; i++) norm(&h[i * D], w.w, w.b, &t[i * D]);
        return t;
    };
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    Vec score(n);
    for (const Layer &l : layers_) {
        const Vec qkv = l.qkv.apply(normed(l.n1), n);
        Vec att(n * D);
        for (size_t head = 0; head < HEADS; head++)
            for (size_t i = 0; i < n; i++) {
                const auto at = [&](size_t row, size_t which) { return &qkv[(row * 3 + which) * D + head * DH]; };
                const float *q = at(i, 0);
                float max = -std::numeric_limits<float>::infinity(), sum = 0;
                for (size_t j = 0; j < n; j++) {
                    const float *k = at(j, 1);
                    float dot = 0;
                    for (size_t d = 0; d < DH; d++) dot += q[d] * k[d];
                    score[j] = dot * scale;
                    max = std::max(max, score[j]);
                }
                for (float &s : score) sum += s = exp_f(s - max);
                const float inv = 1.0f / sum;
                float *o = &att[i * D + head * DH];
                for (size_t j = 0; j < n; j++) {
                    const float w = score[j] * inv, *v = at(j, 2);
                    for (size_t d = 0; d < DH; d++) o[d] += w * v[d];
                }
            }
        add(h.data(), l.out.apply(att, n).data(), h.size());
        Vec mid = l.ff1.apply(normed(l.n2), n);
        for (float &v : mid) v = gelu(v);
        add(h.data(), l.ff2.apply(mid, n).data(), h.size());
    }

    Vec pairs(n * 2 * D); // each sentence with the one before
    for (size_t i = 0; i < n; i++) {
        float pair[2 * D];
        std::copy_n(&h[(i ? i - 1 : 0) * D], D, pair);
        std::copy_n(&h[i * D], D, pair + D);
        norm(pair, head_norm_.w, head_norm_.b, &pairs[i * 2 * D]);
    }
    Vec mid = head1_.apply(pairs, n);
    for (float &v : mid) v = gelu(v);
    const Vec logits = head2_.apply(mid, n);
    std::vector<std::array<float, 3>> out(n);
    for (size_t i = 0; i < n; i++) {
        const float *l = &logits[i * 3], max = std::max({l[0], l[1], l[2]});
        const float e[3] = {exp_f(l[0] - max), exp_f(l[1] - max), exp_f(l[2] - max)}, inv = 1.0f / (e[0] + e[1] + e[2]);
        for (size_t k = 0; k < 3; k++) out[i][k] = e[k] * inv;
    }
    return out;
}

std::vector<Word> TinyPar::format(const std::vector<std::vector<Word>> &pieces, const std::string &lang) const {
    std::vector<Word> all, out;
    for (const auto &p : pieces) all.insert(all.end(), p.begin(), p.end());
    auto sentences = split_sentences(all);
    const size_t n = sentences.size();
    std::vector<std::string> texts;
    std::vector<size_t> upto{0}; // characters before each sentence
    for (const auto &s : sentences) {
        texts.push_back(join(s));
        upto.push_back(upto.back() + char_count(texts.back()));
    }
    std::vector<int> lines(n);
    if (n >= 2 && upto[n] >= MIN_PARA_CHARS) {
        // windows of 60 sentences that share 4
        std::vector<std::array<float, 3>> p(n, {1, 0, 0});
        for (size_t a = 0;; a += 56) {
            const size_t end = std::min(a + 60, n);
            const auto w = predict({texts.begin() + static_cast<ptrdiff_t>(a), texts.begin() + static_cast<ptrdiff_t>(end)}, lang);
            for (size_t k = a ? 4 : 1; k < w.size(); k++) p[a + k] = w[k];
            if (end == n) break;
        }
        for (size_t i = 1, last = 0; i < n; i++) { // last: where the paragraph began
            if (p[i][1] >= tau_line_ && p[i][1] >= p[i][2]) lines[i] = 1;
            else if (p[i][2] >= tau_paragraph_ && i - last >= MIN_SENTENCES && upto[i] - upto[last] >= MIN_CHARS) lines[i] = 2;
            if (lines[i]) last = i;
        }
        for (size_t i = 1, last = 0; i < n; i++) { // long ones are cut at their likeliest place
            if (lines[i]) { last = i; continue; }
            if (i - last < LONG) continue;
            size_t best = last + 3;
            for (size_t j = best; j <= i; j++) if (p[j][2] > p[best][2]) best = j;
            if (p[best][2] < WEAK) continue;
            lines[best] = 2;
            last = i = best;
        }
    }
    for (size_t i = 0; i < n; i++) put(out, std::move(sentences[i]), lines[i]);
    return out;
}

std::vector<Word> Paragrapher::format(const TinyPar &model, const std::vector<Word> &piece, const std::vector<std::string> &ahead, const std::string &lang) {
    auto sentences = split_sentences(piece);
    std::vector<std::string> texts;
    for (const auto &s : sentences) texts.push_back(join(s));
    std::vector<Word> out;
    for (size_t i = 0; i < sentences.size(); i++) {
        const std::string &text = texts[i];
        const size_t chars = char_count(text);
        int lines = 0;
        if (chars) {
            const bool goes_on = !before_.empty() && (!ended_ || starts_lower(text)); // the sentence before
            total_ += chars;
            ended_ = ends_sentence(sentences[i].back().text);
            if (goes_on) {
                before_.back() += (sentences[i][0].join ? "" : " ") + text;
            } else {
                if (before_.size() >= 44) before_.erase(before_.begin());
                before_.push_back(text);
                if (total_ >= MIN_PARA_CHARS && before_.size() > 1) {
                    std::vector<std::string> around = before_;
                    around.insert(around.end(), texts.begin() + static_cast<ptrdiff_t>(i) + 1, texts.end());
                    around.insert(around.end(), ahead.begin(), ahead.end());
                    around.erase(std::remove(around.begin(), around.end(), std::string()), around.end());
                    around.resize(std::min(around.size(), MAX_POS));
                    const auto p = model.predict(around, lang)[before_.size() - 1];
                    if (p[1] >= model.tau_line_ && p[1] >= p[2]) lines = 1;
                    else if (p[2] >= model.tau_paragraph_ && sentences_ >= MIN_SENTENCES && chars_ >= MIN_CHARS) lines = 2;
                    else if (p[2] >= WEAK && sentences_ >= LONG) lines = 2;
                }
                sentences_ = lines ? 1 : sentences_ + 1;
            }
            chars_ = lines ? chars : chars_ + chars;
        }
        put(out, std::move(sentences[i]), lines);
    }
    return out;
}

bool Paragrapher::needs_ahead(const std::vector<Word> &piece) const {
    bool first = before_.empty(), ended = ended_;
    size_t total = total_;
    for (const auto &s : split_sentences(piece)) {
        const std::string text = join(s);
        if (text.empty()) continue;
        total += char_count(text);
        if (total >= MIN_PARA_CHARS && (first || (ended && !starts_lower(text)))) return true;
        first = false;
        ended = ends_sentence(s.back().text);
    }
    return false;
}

} // namespace tinyasrpp
