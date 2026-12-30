#include "text.h"
#include <algorithm>
#include <cmath>
#include "unicode.h"

namespace tinyasrpp {
namespace {
constexpr double LAG = 0.32; // how late the transducer writes a word after its sound (s)

bool any_of(std::u32string_view set, char32_t c) { return set.find(c) != std::u32string_view::npos; }
bool in(char32_t c, char32_t a, char32_t b) { return c >= a && c <= b; }

struct Char { size_t at; char32_t c; };
std::vector<Char> chars(const std::string &s) {
    std::vector<Char> r;
    for (size_t i = 0; i < s.size();) { const size_t at = i; const char32_t c = next_char(s, i); r.push_back({at, c}); }
    return r;
}

std::string replace(std::string_view s, char32_t from, char32_t to) {
    std::string r;
    for (size_t i = 0; i < s.size();) { const char32_t c = next_char(s, i); append(r, c == from ? to : c); }
    return r;
}

using Range = std::pair<size_t, size_t>; // characters [first, second)

// The characters of a cluster of w as a unit of its own, timed by the tokens it falls in.
W unit(const W &w, const std::vector<Char> &ch, Range r, bool join) {
    const auto time = [&](size_t byte) {
        for (size_t i = w.ts.size(); i-- > 0;) if (w.ts[i].first <= byte) return w.ts[i].second;
        return w.t;
    };
    const size_t b0 = ch[r.first].at, b1 = r.second < ch.size() ? ch[r.second].at : w.w.size();
    W u = w;
    u.w = w.w.substr(b0, b1 - b0);
    u.t = time(b0);
    u.te = u.tw = time(ch[r.second - 1].at);
    u.ts = {{0, u.t}};
    u.join = join;
    return u;
}

// Clusters that start wherever starts(i) says.
template <class F> std::vector<Range> split(size_t n, const F &starts) {
    std::vector<Range> cl;
    size_t a = 0;
    for (size_t i = 1; i <= n; i++) if (i == n || starts(i)) { cl.push_back({a, i}); a = i; }
    return cl;
}

// A letter of a script written without spaces.
bool wide(char32_t c) { return c >= 0x2E80 && is_alphabetic(c); }

// One unit per character; a run of other letters or digits (with . , : % in it) is one unit; punctuation stays with the
// unit before, an opening quote or bracket goes with the one after.
void char_units(const W &w, std::vector<W> &out) {
    const auto ch = chars(w.w);
    const auto run = [](char32_t c) { return is_alphanumeric(c) && !wide(c); };
    const auto opening = [](char32_t c) { return any_of(U"«“「『《(（\"", c); };
    const auto cl = split(ch.size(), [&](size_t i) {
        const char32_t c = ch[i].c, p = ch[i - 1].c;
        return !opening(p) && (wide(c) || opening(c) || (run(c) && !(run(p) || any_of(U".,:'-%", p))));
    });
    for (size_t k = 0; k < cl.size(); k++) out.push_back(unit(w, ch, cl[k], k > 0 || w.join));
}

// Syllables: first clusters (a consonant or independent vowel with its subscripts and signs; a Latin or digit run), then,
// from the right, a bare consonant becomes the final consonant of the syllable before when that has none yet.
void khmer_units(const W &w, std::vector<W> &out) {
    const auto khmer = [](char32_t c) { return in(c, 0x1780, 0x17FF); };
    const auto latin = [&](char32_t c) { return (c < 0x80 && is_alphanumeric(c)) || (is_alphabetic(c) && !khmer(c)); };
    const auto ch = chars(w.w);
    if (std::none_of(ch.begin(), ch.end(), [&](const Char &c) { return khmer(c.c); })) { out.push_back(w); return; }
    auto cl = split(ch.size(), [&](size_t i) {
        const char32_t c = ch[i].c, p = ch[i - 1].c;
        if (p == 0x17D2) return false;
        if (in(c, 0x1780, 0x17B3)) return true;
        if (latin(c)) return !(latin(p) || any_of(U".,:'-", p));
        return any_of(U"«(\"“", c);
    });
    const auto has = [&](Range r, char32_t c) { for (size_t i = r.first; i < r.second; i++) if (ch[i].c == c) return true; return false; };
    const auto bare = [&](Range r) { // one consonant and only signs that are no vowels
        if (!in(ch[r.first].c, 0x1780, 0x17A2)) return false;
        for (size_t i = r.first + 1; i < r.second; i++) if (!in(ch[i].c, 0x17C9, 0x17D1) && ch[i].c != 0x17D3 && ch[i].c != 0x17DD) return false;
        return true;
    };
    std::vector<char> fin, keep(cl.size(), 1);
    for (const Range &r : cl) fin.push_back(has(r, 0x17CB)); // with the bantoc sign it is itself a final
    for (size_t i = cl.size(); i-- > 1;) {
        // before a subscript cluster, between two vowel-less consonants, a bare consonant starts its own syllable
        const bool before_sub = i + 1 < cl.size() && keep[i + 1] && has(cl[i + 1], 0x17D2);
        const bool own = before_sub && bare(cl[i - 1]) && !has(cl[i], 0x17CB);
        const char32_t p = ch[cl[i - 1].second - 1].c;
        if (keep[i] && bare(cl[i]) && !own && !fin[i - 1] && khmer(p) && !in(p, 0x17D4, 0x17DC)) {
            cl[i - 1].second = cl[i].second;
            fin[i - 1] = 1;
            keep[i] = 0;
        }
    }
    for (size_t k = 0; k < cl.size(); k++) if (keep[k]) out.push_back(unit(w, ch, cl[k], k > 0 || w.join));
}

int64_t frames(double seconds) { return static_cast<int64_t>(std::round(seconds / 0.04)); }

// The part of w that ends before its trailing `marks`.
template <class F> std::string_view trim_end(std::string_view w, const F &marks) {
    for (size_t i = w.size(); i > 0;) { const size_t end = i; if (!marks(prev_char(w, i))) return w.substr(0, end); }
    return {};
}
} // namespace

std::vector<W> words(const std::vector<std::string> &pieces, const std::vector<Token> &tk, double t0) {
    std::vector<W> out;
    for (const Token &k : tk) {
        if (k.id == EOU_TOKEN) continue;
        const std::string p = k.id < pieces.size() ? pieces[k.id] : "";
        const double t = t0 + k.frame * 0.04;
        if (out.empty() || p.compare(0, 3, "▁") == 0) {
            W w;
            for (size_t i = 0; i < p.size();) { const char32_t c = next_char(p, i); if (c != U'▁') append(w.w, c); }
            w.t = w.te = w.tw = t;
            w.ts = {{0, t}};
            out.push_back(std::move(w));
        } else {
            W &w = out.back();
            w.ts.push_back({w.w.size(), t});
            w.w += p;
            w.te = t;
            for (size_t i = 0; i < p.size();) if (is_alphanumeric(next_char(p, i))) { w.tw = t; break; }
        }
        out.back().lp = k.logp;
        out.back().logp_sum += k.logp;
        out.back().tokens++;
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const W &w) { return w.w.empty(); }), out.end());
    return out;
}

std::vector<W> units(std::vector<W> ws, Units mode) {
    if (mode == Units::Word) return ws;
    std::vector<W> out;
    for (W &w : ws) {
        if (mode == Units::Khmer) { khmer_units(w, out); continue; }
        bool any = false;
        for (size_t i = 0; i < w.w.size() && !any;) any = wide(next_char(w.w, i));
        if (any) char_units(w, out); else out.push_back(std::move(w));
    }
    return out;
}

// A word ends at its last emission and begins where the one before ended, without the silence at both ends.
std::vector<std::pair<float, float>> spans(const std::vector<W> &ws, double from, const std::function<int(int64_t)> &voiced) {
    std::vector<std::pair<int64_t, int64_t>> out;
    for (const W &w : ws) {
        int64_t a = std::max(frames(w.t - LAG), frames(from));
        int64_t b = std::max(frames(std::max(w.tw, w.t) + 0.04 - LAG), a + 1);
        while (b - a > 1 && voiced(a) == 0) a++;
        while (b - a > 1 && voiced(b - 1) == 0) b--;
        out.push_back({a, b});
        from = static_cast<double>(b) * 0.04;
    }
    // words a short gap apart touch
    for (size_t i = 1; i < out.size(); i++) if (out[i].first - out[i - 1].second <= 3) out[i - 1].second = out[i].first;
    std::vector<std::pair<float, float>> r;
    for (const auto &[a, b] : out) r.push_back({static_cast<float>(static_cast<double>(a) * 0.04), static_cast<float>(static_cast<double>(b) * 0.04)});
    return r;
}

void heard_until(W &w, double t) { w.tw = std::max(w.tw, t + LAG - 0.04); }

std::vector<Word> finish_words(const std::vector<W> &ws, const LangInfo &lang, double from, const std::function<int(int64_t)> &voiced) {
    const std::vector<W> us = units(ws, lang.units);
    const auto sp = spans(us, from, voiced);
    std::vector<Word> out;
    for (size_t i = 0; i < us.size(); i++) {
        std::string t = us[i].w;
        if (lang.quotes) t = replace(replace(t, U'«', lang.quotes->first), U'»', lang.quotes->second);
        const float p = us[i].tokens ? std::exp(us[i].logp_sum / static_cast<float>(us[i].tokens)) : 0.0f;
        out.push_back({std::move(t), sp[i].first, sp[i].second, us[i].join, p});
    }
    return out;
}

std::optional<size_t> longest_pause(const std::vector<W> &ws) {
    std::optional<size_t> best;
    double g = 0;
    for (size_t j = 0; j + 1 < ws.size(); j++) if (ws[j + 1].t - ws[j].te > g) { g = ws[j + 1].t - ws[j].te; best = j; }
    return best;
}

void own_marks(LangInfo &lang) {
    const std::string_view code = base_code(lang.code);
    const auto is = [&](std::initializer_list<std::string_view> codes) { return std::find(codes.begin(), codes.end(), code) != codes.end(); };
    if (is({"ja", "yue"})) { lang.full_stop = U'。'; lang.ends = "。？！"; lang.trim = "，、；："; }
    else if (is({"as", "bn", "or", "pa"})) { lang.full_stop = U'।'; lang.ends = "।"; }
    else if (code == "am") { lang.full_stop = U'።'; lang.ends = "።፧"; lang.trim = "፣፤፥፦"; }
    else if (code == "hy") { lang.full_stop = U'։'; lang.ends = "։"; lang.trim = "՝"; }
    else if (code == "my") { lang.full_stop = U'။'; lang.ends = "။"; lang.trim = "၊"; }
}

bool is_end(std::string_view w, const LangInfo &lang) {
    size_t i = w.size();
    if (i == 0) return false;
    char32_t c = prev_char(w, i);
    if (c == U'"' || c == U'»' || c == U'」') {
        if (i == 0) return false;
        c = prev_char(w, i);
    }
    return any_of(U".?!…។؟", c) || contains(lang.ends, c);
}

std::string_view trim_trail(std::string_view w, const LangInfo &lang) {
    return trim_end(w, [&](char32_t c) { return any_of(U",;:—–-،؛", c) || contains(lang.trim, c); });
}

std::string with_full_stop(std::string_view w, const LangInfo &lang) {
    std::string s(trim_trail(w, lang));
    append(s, lang.full_stop);
    return s;
}

std::string cap(const std::string &w) {
    for (size_t i = 0; i < w.size();) {
        const size_t at = i;
        const char32_t c = next_char(w, i);
        if (!is_alphanumeric(c)) continue;
        if (!is_alphabetic(c)) break;
        std::string s = w.substr(0, at);
        append_upper(s, c);
        return s + w.substr(i);
    }
    return w;
}

std::string norm(std::string_view w) {
    const std::string l = to_lowercase(w);
    std::string r;
    for (size_t i = 0; i < l.size();) { const char32_t c = next_char(l, i); if (is_alphanumeric(c)) append(r, c); }
    return r;
}

// The model puts quote marks in the right places but often picks the wrong direction: a mark in front of a word opens,
// one after it closes; then marks without a partner are dropped.
std::vector<W> balance_quotes(std::vector<W> ws) {
    std::vector<size_t> open;
    for (size_t k = 0; k < ws.size(); k++) {
        std::string &w = ws[k].w;
        size_t n = 0;
        while (n < w.size()) { size_t i = n; if (is_alphanumeric(next_char(w, i))) break; n = i; }
        w = replace(std::string_view(w).substr(0, n), U'»', U'«') + w.substr(n);
        n = w.size();
        while (n > 0) { size_t i = n; if (is_alphanumeric(prev_char(w, i))) break; n = i; }
        w = w.substr(0, n) + replace(std::string_view(w).substr(n), U'«', U'»');
        std::string t;
        for (size_t i = 0; i < w.size();) {
            const char32_t c = next_char(w, i);
            if (c == U'«') open.push_back(k);
            if (c == U'»') { if (open.empty()) continue; open.pop_back(); }
            append(t, c);
        }
        w = std::move(t);
    }
    for (size_t k : open) {
        const size_t at = ws[k].w.rfind("«");
        if (at != std::string::npos) ws[k].w.erase(at, 2);
    }
    ws.erase(std::remove_if(ws.begin(), ws.end(), [](const W &w) { return w.w.empty(); }), ws.end());
    return ws;
}

// No mark, or a plain full stop. Not Khmer: its chat style has no mark at the end of a message.
bool open_end(const std::string &w, const LangInfo &lang) {
    if (lang.code == "km") return false;
    if (!is_end(w, lang)) return true;
    size_t i = w.size();
    return prev_char(w, i) == lang.full_stop && (w.size() < 3 || w.compare(w.size() - 3, 3, "...") != 0);
}

std::string close(const std::string &w, bool finished, const LangInfo &lang) {
    const std::string_view base = trim_end(w, [&](char32_t c) { return c == lang.full_stop; });
    return finished ? with_full_stop(base, lang) : std::string(trim_trail(base, lang)) + "...";
}

} // namespace tinyasrpp
