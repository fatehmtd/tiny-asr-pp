// The .tzf model file: settings, tensors and vocabulary. Every size is checked against the file, so a corrupted one is an
// Error, never a crash.
#pragma once
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include "error.h"
#include "gzip.h"
#include "kernels.h"

namespace tinyasrpp {

constexpr const char *SHAPE = "model file: a tensor has an unexpected shape (corrupted or wrong version?)";
constexpr const char *SETTING = "model file: a setting is missing or out of range (corrupted or wrong version?)";

uint32_t le(const uint8_t *p, size_t bytes); // little-endian
float half(uint32_t bits);                 // a 16-bit float

struct FileCloser { void operator()(std::FILE *f) const { std::fclose(f); } };
using File = std::unique_ptr<std::FILE, FileCloser>;
File open_file(const char *utf8_path); // null: cannot open

// A tensor as stored: f32 values, or int8 / int4 codes with a scale per `group` codes of a row.
struct Tensor {
    std::vector<size_t> dims;
    Vec f; // f32 values, unless bits != 0:
    int bits = 0;
    size_t group = 0, row = 0; // row: codes per row, padded to a multiple of group
    std::vector<uint8_t> raw;
    Vec scales;

    size_t rows() const { return dims.empty() ? 0 : dims[0]; }
    size_t cols() const { size_t n = 1; for (size_t i = 1; i < dims.size(); i++) n *= dims[i]; return dims.empty() ? 0 : n; }
    int code(size_t r, size_t c) const {
        const size_t i = r * row + c;
        if (bits == 8) return static_cast<int8_t>(raw[i]);
        return (i % 2 == 0 ? raw[i / 2] & 15 : raw[i / 2] >> 4) - 8;
    }
    float scale(size_t r, size_t c) const { return scales[r * (row / group) + c / group]; }
    bool per_row(size_t k) const { return bits == 8 && row == k && group == k; } // one scale per row, no padding
    Vec floats() const; // rows x cols, padding dropped
};

class Tensors {
public:
    // The memory must stay valid while this lives; a file is read one tensor at a time. Gzip data is unpacked first, whole.
    Tensors(const uint8_t *data, size_t len);
    explicit Tensors(File file);

    std::map<std::string, int32_t> cfg;
    std::map<std::string, std::string> text;
    std::vector<std::string> pieces;

    size_t setting(const std::string &k, size_t lo, size_t hi) const;
    const std::string *text_of(const std::string &k) const;
    bool has(const std::string &k) const { return t_.count(k) != 0; }
    Tensor take(const std::string &k);                      // removes it
    Vec vec(const std::string &k, size_t n);                // of exactly n values
    Vec vec_in(const std::string &k, size_t lo, size_t hi); // of lo..=hi values
    float scalar(const std::string &k) { return vec(k, 1)[0]; }
    // k.weight (n x cols; n = 0: any) and, with `bias`, k.bias. Integer weights stay integer when the groups allow it.
    Linear linear(const std::string &k, bool bias, size_t n, size_t cols);
    Linear linear_named(const std::string &weight, const std::string &bias, size_t n, size_t cols); // bias "": none
    static Linear pack(const Tensor &t); // the same without a bias
    // A 3x3 convolution (cout x cin x 3 x 3, with bias) over rows whose column (a * 3 + b) * cin + ci is PyTorch's
    // ci * 9 + a * 3 + b.
    Linear conv_linear(const std::string &k, size_t cout, size_t cin);

private:
    struct Meta { std::vector<size_t> dims; int bits; size_t group, row, off, len, scale_off, scale_len; bool half; };
    void parse();
    void unpack(const uint8_t *data, size_t len);
    void read(size_t off, void *dst, size_t n);
    size_t skip(size_t n); // moves pos_ on; returns where it was
    void align4() { skip((4 - pos_ % 4) % 4); }
    uint32_t number(size_t bytes);
    std::string string();

    Bytes unpacked_;
    const uint8_t *data_ = nullptr;
    File file_;
    size_t len_ = 0, pos_ = 0, at_ = 0; // at_: where the file itself stands
    std::map<std::string, Meta> t_;
};

} // namespace tinyasrpp
