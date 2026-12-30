// What the example programs share: reading files, and text out of the library's JSON.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

inline std::vector<uint8_t> read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(1); }
    return {std::istreambuf_iterator<char>(f), {}};
}

// 16-bit or float mono 16 kHz.
inline std::vector<float> read_wav(const std::string &path) {
    const auto b = read_file(path);
    auto u16 = [&](size_t i) { return static_cast<unsigned>(b[i] | b[i + 1] << 8); };
    auto u32 = [&](size_t i) { return static_cast<size_t>(u16(i)) | static_cast<size_t>(u16(i + 2)) << 16; };
    unsigned bits = 0;
    if (b.size() >= 12 && !std::memcmp(&b[0], "RIFF", 4) && !std::memcmp(&b[8], "WAVE", 4))
        for (size_t p = 12; p + 8 <= b.size();) {
            const size_t len = u32(p + 4), d = p + 8;
            if (!std::memcmp(&b[p], "fmt ", 4) && d + 16 <= b.size()) {
                if (u16(d + 2) != 1 || u32(d + 4) != 16000) break;
                bits = u16(d + 14);
            } else if (!std::memcmp(&b[p], "data", 4)) {
                const size_t n = std::min(len, b.size() - d);
                std::vector<float> x;
                if (bits == 16) for (size_t i = 0; i + 1 < n; i += 2) x.push_back(static_cast<int16_t>(u16(d + i)) / 32768.0f);
                else if (bits == 32) { x.resize(n / 4); std::memcpy(x.data(), &b[d], x.size() * 4); }
                else break;
                return x;
            }
            p = d + len + (len & 1);
        }
    std::fprintf(stderr, "%s: not a mono 16 kHz WAV of 16-bit or float samples\n", path.c_str());
    std::exit(1);
}

// The words in a piece of the library's JSON as text: a space before each, except those with "join":true.
// shortcut: knows only the JSON this library writes (its \u escapes are control characters, dropped here); use a JSON
// parser in a real program.
inline std::string text_of(const std::string &json) {
    static const char key[] = "{\"text\":\"", join[] = ",\"join\":true";
    std::string out;
    for (size_t p = json.find(key); p != std::string::npos; p = json.find(key, p)) {
        std::string w;
        for (p += sizeof key - 1; p < json.size() && json[p] != '"'; p++) {
            if (json[p] != '\\') { w += json[p]; continue; }
            const char c = json[++p];
            if (c == 'u') p += 4;
            else w += c == 'n' ? '\n' : c;
        }
        const std::string rest = json.substr(p, json.find('}', p) - p);
        if (!out.empty() && rest.find(join) == std::string::npos) out += ' ';
        out += w;
    }
    return out;
}
