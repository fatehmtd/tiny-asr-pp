#include "unicode.h"
#include <algorithm>
#include <cstdint>
#include <iterator>

namespace tinyasrpp {
namespace {
struct Range { uint32_t a, b; };
struct Case { uint32_t c, to[3]; };
#include "unicode_tables.inc"

template <size_t N> bool in(const Range (&t)[N], char32_t c) {
    const Range *r = std::upper_bound(t, t + N, c, [](char32_t v, const Range &x) { return v < x.a; });
    return r != t && c <= r[-1].b;
}

template <size_t N> void append_case(const Case (&t)[N], std::string &s, char32_t c) {
    const Case *r = std::lower_bound(t, t + N, c, [](const Case &x, char32_t v) { return x.c < v; });
    if (r == t + N || r->c != c) return append(s, c);
    for (uint32_t u : r->to) if (u) append(s, u);
}
} // namespace

bool valid_utf8(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        const auto b = [&](size_t k) { return k < s.size() ? static_cast<unsigned char>(s[k]) : 0u; };
        const unsigned c = b(i);
        const size_t n = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
        if (n == 0) return false;
        for (size_t k = 1; k < n; k++) if ((b(i + k) & 0xc0) != 0x80) return false;
        // overlong forms, surrogates, beyond U+10FFFF
        if ((c == 0xe0 && b(i + 1) < 0xa0) || (c == 0xed && b(i + 1) >= 0xa0) || (c == 0xf0 && b(i + 1) < 0x90) || (c == 0xf4 && b(i + 1) >= 0x90)) return false;
        i += n;
    }
    return true;
}

char32_t next_char(std::string_view s, size_t &i) {
    const auto b = [&] { return i < s.size() ? static_cast<unsigned char>(s[i++]) & 0x3fu : 0u; };
    const unsigned c = static_cast<unsigned char>(s[i++]);
    if (c < 0x80) return c;
    char32_t r = c & (c < 0xe0 ? 0x1f : c < 0xf0 ? 0x0f : 0x07);
    for (int n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3; n > 0; n--) r = r << 6 | b();
    return r;
}

char32_t prev_char(std::string_view s, size_t &i) {
    do i--; while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xc0) == 0x80);
    size_t j = i;
    return next_char(s, j);
}

void append(std::string &s, char32_t c) {
    const auto p = [&](char32_t v) { s += static_cast<char>(static_cast<unsigned char>(v)); };
    if (c < 0x80) p(c);
    else if (c < 0x800) { p(0xc0 | c >> 6); p(0x80 | (c & 63)); }
    else if (c < 0x10000) { p(0xe0 | c >> 12); p(0x80 | (c >> 6 & 63)); p(0x80 | (c & 63)); }
    else { p(0xf0 | c >> 18); p(0x80 | (c >> 12 & 63)); p(0x80 | (c >> 6 & 63)); p(0x80 | (c & 63)); }
}

bool contains(std::string_view s, char32_t c) {
    for (size_t i = 0; i < s.size();) if (next_char(s, i) == c) return true;
    return false;
}

bool is_alphabetic(char32_t c) { return in(ALPHABETIC, c); }
bool is_numeric(char32_t c) { return in(NUMERIC, c); }
bool is_whitespace(char32_t c) { return in(WHITE_SPACE, c); }
bool is_uppercase(char32_t c) { return in(UPPERCASE, c); }
bool is_lowercase(char32_t c) { return in(LOWERCASE, c); }
void append_upper(std::string &s, char32_t c) { append_case(TO_UPPER, s, c); }
void append_lower(std::string &s, char32_t c) { append_case(TO_LOWER, s, c); }

std::string to_lowercase(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const size_t at = i;
        const char32_t c = next_char(s, i);
        if (c != U'Σ') { append_lower(out, c); continue; }
        // a sigma after a letter and not before one is a final sigma (accents and the like do not count)
        bool before = false, after = false;
        for (size_t j = at; j > 0;) { const char32_t p = prev_char(s, j); if (!in(CASE_IGNORABLE, p)) { before = in(CASED, p); break; } }
        for (size_t j = i; j < s.size();) { const char32_t n = next_char(s, j); if (!in(CASE_IGNORABLE, n)) { after = in(CASED, n); break; } }
        append(out, before && !after ? U'ς' : U'σ');
    }
    return out;
}

std::string_view trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b) { size_t i = a; if (!is_whitespace(next_char(s, i))) break; a = i; }
    while (b > a) { size_t i = b; if (!is_whitespace(prev_char(s, i))) break; b = i; }
    return s.substr(a, b - a);
}

std::vector<std::string_view> split_whitespace(std::string_view s) {
    std::vector<std::string_view> out;
    size_t a = 0; // where the word began
    for (size_t i = 0; i < s.size();) {
        const size_t at = i;
        if (!is_whitespace(next_char(s, i))) continue;
        if (at > a) out.push_back(s.substr(a, at - a));
        a = i;
    }
    if (a < s.size()) out.push_back(s.substr(a));
    return out;
}

bool same_code(std::string_view a, std::string_view b) {
    const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c == '_' ? '-' : c; };
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [&](char x, char y) { return low(x) == low(y); });
}

} // namespace tinyasrpp
