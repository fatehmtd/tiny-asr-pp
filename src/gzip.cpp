#include "gzip.h"
#include <array>
#include "error.h"
#include "tensors.h"
#include "../third_party/miniz/miniz_tinfl.c"

namespace tinyasrpp {
namespace {
using Table = std::array<std::array<uint32_t, 256>, 8>;

constexpr Table crc_table() {
    Table t{};
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xedb88320 : 0);
        t[0][i] = c;
    }
    for (size_t k = 1; k < 8; k++)
        for (size_t i = 0; i < 256; i++) t[k][i] = t[k - 1][i] >> 8 ^ t[0][t[k - 1][i] & 255];
    return t;
}
constexpr Table CRC = crc_table();

uint32_t crc32(const uint8_t *p, size_t n) { // eight bytes at a time: models have 40 MB
    uint32_t c = ~0u;
    for (; n >= 8; p += 8, n -= 8) {
        c ^= le(p, 4);
        c = CRC[7][c & 255] ^ CRC[6][c >> 8 & 255] ^ CRC[5][c >> 16 & 255] ^ CRC[4][c >> 24] ^ CRC[3][p[4]] ^ CRC[2][p[5]] ^ CRC[1][p[6]] ^ CRC[0][p[7]];
    }
    for (; n > 0; p++, n--) c = c >> 8 ^ CRC[0][(c ^ *p) & 255];
    return ~c;
}
} // namespace

bool is_gzip(const uint8_t *p, size_t n) { return p && n >= 2 && p[0] == 0x1f && p[1] == 0x8b; }

Bytes gunzip(const uint8_t *p, size_t n) {
    const Error bad("model file: damaged gzip data");
    if (!is_gzip(p, n) || n < 18 || p[2] != 8 || p[3] & 0xe0) throw bad;
    const uint8_t flags = p[3];
    const size_t end = n - 8; // then: checksum and size
    size_t at = 10;
    if (flags & 4) at += 2 + le(p + 10, 2);
    for (const int text : {8, 16}) // the file's name, a comment
        if (flags & text) {
            while (at < end && p[at]) at++;
            at++;
        }
    if (flags & 2) at += 2;
    if (at >= end) throw bad;

    Bytes out;
    out.n = le(p + n - 4, 4);
    if (out.n / 1032 > n) throw bad; // more than deflate can hold: do not even ask for the memory
    out.p.reset(new uint8_t[out.n + 1]);
    tinfl_decompressor d;
    tinfl_init(&d);
    size_t in = end - at, size = out.n;
    const auto status = tinfl_decompress(&d, p + at, &in, out.p.get(), out.p.get(), &size, TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
    if (status != TINFL_STATUS_DONE || in != end - at || size != out.n || crc32(out.p.get(), size) != le(p + end, 4)) throw bad;
    return out;
}

} // namespace tinyasrpp
