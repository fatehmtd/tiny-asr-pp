#pragma once
#include <stdexcept>

namespace tinyasrpp {
// What the C API reports in `err`.
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
} // namespace tinyasrpp
