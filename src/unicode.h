// UTF-8 and the character classes of Rust's `char`, which upstream's text rules are written in.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace tinyasrpp {

bool valid_utf8(std::string_view s);
// The character at byte i of valid UTF-8; moves i past it.
char32_t next_char(std::string_view s, size_t &i);
// The character that ends at byte i; moves i to its start.
char32_t prev_char(std::string_view s, size_t &i);
void append(std::string &s, char32_t c);
bool contains(std::string_view s, char32_t c);

bool is_alphabetic(char32_t c);
bool is_numeric(char32_t c);
bool is_whitespace(char32_t c);
bool is_uppercase(char32_t c);
bool is_lowercase(char32_t c);
inline bool is_alphanumeric(char32_t c) { return is_alphabetic(c) || is_numeric(c); }

void append_upper(std::string &s, char32_t c); // up to 3 characters
void append_lower(std::string &s, char32_t c);
std::string to_lowercase(std::string_view s); // with the final sigma rule
std::string_view trim(std::string_view s);
std::vector<std::string_view> split_whitespace(std::string_view s); // no empty ones
inline size_t char_count(std::string_view s) { size_t n = 0; for (char c : s) n += (static_cast<unsigned char>(c) & 0xc0) != 0x80; return n; }

// Language codes: the same one, in any case and with "_" or "-"; and the plain language of "uz-Cyrl".
bool same_code(std::string_view a, std::string_view b);
inline std::string_view base_code(std::string_view c) { return c.substr(0, c.find_first_of("-_")); }

} // namespace tinyasrpp
