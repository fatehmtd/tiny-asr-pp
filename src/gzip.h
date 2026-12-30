// Model files as tinyasr ships them: compressed with gzip.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace tinyasrpp {

struct Bytes { std::unique_ptr<uint8_t[]> p; size_t n = 0; };

bool is_gzip(const uint8_t *p, size_t n);
Bytes gunzip(const uint8_t *p, size_t n); // an Error if it is damaged; its checksum is verified

} // namespace tinyasrpp
