#include "tensors.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include "par.h"
#include "unicode.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace tinyasrpp {
namespace {
constexpr const char *TRUNCATED = "model file: truncated";
constexpr const char *BAD = "model file: corrupted tensor header";
constexpr const char *MISSING = "model file: a tensor is missing (corrupted or wrong version?)";

size_t mul(size_t a, size_t b) {
    if (b != 0 && a > SIZE_MAX / b) throw Error(BAD);
    return a * b;
}
} // namespace

uint32_t le(const uint8_t *p, size_t n) {
    uint32_t v = 0;
    for (size_t i = 0; i < n; i++) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}

float half(uint32_t h) {
    const uint32_t s = (h >> 15) << 31, e = (h >> 10) & 31, m = h & 0x3ff;
    if (e == 0) { // zero or subnormal: m * 2^-24, exact
        const float v = static_cast<float>(m) * 5.9604644775390625e-8f;
        return s ? -v : v;
    }
    return float_of(s | (e == 31 ? 255 : e + 112) << 23 | m << 13);
}

File open_file(const char *path) {
#ifdef _WIN32
    const int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path, -1, w.data(), n);
    return File(_wfopen(w.c_str(), L"rb"));
#else
    return File(std::fopen(path, "rb"));
#endif
}

Vec Tensor::floats() const {
    if (bits == 0) return f;
    Vec out;
    out.reserve(rows() * cols());
    for (size_t r = 0; r < rows(); r++)
        for (size_t c = 0; c < cols(); c++) out.push_back(static_cast<float>(code(r, c)) * scale(r, c));
    return out;
}

void Tensors::unpack(const uint8_t *data, size_t len) {
    unpacked_ = gunzip(data, len);
    data_ = unpacked_.p.get();
    len_ = unpacked_.n;
}

Tensors::Tensors(const uint8_t *data, size_t len) : data_(data), len_(len) {
    if (is_gzip(data, len)) unpack(data, len);
    parse();
}

Tensors::Tensors(File file) : file_(std::move(file)) {
    if (!file_) throw Error("model file: cannot open");
    // `long` has 32 bits on Windows: files of 2 GB and more are refused there (models have about 20 MB)
    if (std::fseek(file_.get(), 0, SEEK_END) != 0) throw Error("model file: cannot read");
    const long n = std::ftell(file_.get());
    if (n < 0 || std::fseek(file_.get(), 0, SEEK_SET) != 0) throw Error("model file: cannot read");
    len_ = static_cast<size_t>(n);
    uint8_t magic[2] = {0, 0};
    read(0, magic, std::min<size_t>(len_, 2));
    if (is_gzip(magic, 2)) {
        const std::unique_ptr<uint8_t[]> b(new uint8_t[len_]);
        read(0, b.get(), len_);
        file_.reset();
        unpack(b.get(), len_);
    }
    parse();
}

void Tensors::read(size_t off, void *dst, size_t n) {
    if (n > len_ || off > len_ - n) throw Error(TRUNCATED);
    if (n == 0) return;
    if (data_) { std::memcpy(dst, data_ + off, n); return; }
    if (at_ != off && std::fseek(file_.get(), static_cast<long>(off), SEEK_SET) != 0) throw Error(TRUNCATED);
    if (std::fread(dst, 1, n, file_.get()) != n) throw Error(TRUNCATED);
    at_ = off + n;
}

size_t Tensors::skip(size_t n) {
    const size_t start = pos_;
    if (n > len_ - pos_) throw Error(TRUNCATED);
    pos_ += n;
    return start;
}

uint32_t Tensors::number(size_t bytes) {
    uint8_t b[4];
    read(skip(bytes), b, bytes);
    return le(b, bytes);
}

std::string Tensors::string() {
    std::string s(number(2), '\0');
    const size_t off = skip(s.size());
    read(off, s.data(), s.size());
    if (!valid_utf8(s)) throw Error("model file: bad utf-8");
    return s;
}

void Tensors::parse() {
    char magic[4];
    read(skip(4), magic, 4);
    if (std::memcmp(magic, "TZF", 3) != 0 || magic[3] < '3' || magic[3] > '7') throw Error("not a tinyasr model file (TZF3 to TZF7)");
    for (uint32_t n = number(4); n > 0; n--) { std::string k = string(); cfg[k] = static_cast<int32_t>(number(4)); }
    for (uint32_t n = number(4); n > 0; n--) { std::string k = string(); text[k] = string(); }
    for (uint32_t n = number(4); n > 0; n--) {
        const std::string k = string();
        const bool integer = number(1) == 1;
        Meta m{};
        size_t total = 1;
        for (uint32_t d = number(1); d > 0; d--) { m.dims.push_back(number(4)); total = mul(total, m.dims.back()); }
        if (!integer) {
            align4();
            m.len = mul(total, 4);
            m.off = skip(m.len);
        } else {
            m.bits = static_cast<int>(number(1));
            m.group = number(4);
            m.half = number(1) == 1;
            if (m.dims.empty() || total == 0 || m.group == 0) throw Error(BAD);
            if (m.bits != 8 && m.bits != 4) throw Error("model file: unsupported integer width");
            align4();
            m.row = mul(par::div_ceil(total / m.dims[0], m.group), m.group);
            const size_t codes = mul(m.dims[0], m.row);
            m.len = m.bits == 8 ? codes : par::div_ceil(codes, 2);
            m.off = skip(m.len);
            align4();
            m.scale_len = mul(codes / m.group, m.half ? 2 : 4);
            m.scale_off = skip(m.scale_len);
        }
        t_[k] = std::move(m);
    }
    for (uint32_t n = number(4); n > 0; n--) pieces.push_back(string());
}

size_t Tensors::setting(const std::string &k, size_t lo, size_t hi) const {
    const auto it = cfg.find(k);
    if (it == cfg.end() || it->second < 0 || static_cast<size_t>(it->second) < lo || static_cast<size_t>(it->second) > hi) throw Error(SETTING);
    return static_cast<size_t>(it->second);
}

const std::string *Tensors::text_of(const std::string &k) const {
    const auto it = text.find(k);
    return it == text.end() ? nullptr : &it->second;
}

Tensor Tensors::take(const std::string &k) {
    const auto it = t_.find(k);
    if (it == t_.end()) throw Error(MISSING);
    const Meta m = std::move(it->second);
    t_.erase(it);
    Tensor t;
    t.dims = m.dims;
    std::vector<uint8_t> b(m.bits ? m.scale_len : m.len);
    read(m.bits ? m.scale_off : m.off, b.data(), b.size());
    const size_t size = m.bits && m.half ? 2 : 4;
    Vec v(b.size() / size);
    for (size_t i = 0; i < v.size(); i++) v[i] = size == 2 ? half(le(&b[i * 2], 2)) : float_of(le(&b[i * 4], 4));
    if (m.bits == 0) { t.f = std::move(v); return t; }
    t.bits = m.bits;
    t.group = m.group;
    t.row = m.row;
    t.scales = std::move(v);
    t.raw.resize(m.len);
    read(m.off, t.raw.data(), m.len);
    return t;
}

Vec Tensors::vec(const std::string &k, size_t n) { return vec_in(k, n, n); }

Vec Tensors::vec_in(const std::string &k, size_t lo, size_t hi) {
    Vec v = take(k).floats();
    if (v.size() < lo || v.size() > hi) throw Error(SHAPE);
    return v;
}

Linear Tensors::linear(const std::string &k, bool bias, size_t n, size_t cols) { return linear_named(k + ".weight", bias ? k + ".bias" : "", n, cols); }

Linear Tensors::linear_named(const std::string &weight, const std::string &bias, size_t n, size_t cols) {
    const Tensor t = take(weight);
    if (t.rows() == 0 || (n != 0 && n != t.rows()) || t.cols() != cols || cols == 0) throw Error(SHAPE);
    Linear l = pack(t);
    if (!bias.empty()) l.b = vec(bias, t.rows());
    return l;
}

Linear Tensors::pack(const Tensor &t) {
    const size_t rows = t.rows(), cols = t.cols();
    Linear l;
    if (t.bits != 0 && t.row == cols && t.group % 16 == 0)
        l.q.emplace(rows, cols, t.group, t.bits == 4, [&](size_t j, size_t p) { return t.code(j, p); }, [&](size_t j, size_t c) { return t.scale(j, c * t.group); });
    else l.f = Packed::from_rows(t.floats().data(), rows, cols, cols);
    return l;
}

Linear Tensors::conv_linear(const std::string &k, size_t cout, size_t cin) {
    const size_t cols = 9 * cin;
    const Tensor t = take(k + ".weight");
    if (t.rows() != cout || t.cols() != cols) throw Error(SHAPE);
    Linear l;
    l.b = vec(k + ".bias", cout);
    const auto perm = [&](size_t p) { return (p % cin) * 9 + p / cin; };
    if (t.bits != 0 && t.row == cols && t.group == cols && cols % 16 == 0) {
        l.q.emplace(cout, cols, cols, t.bits == 4, [&](size_t j, size_t p) { return t.code(j, perm(p)); }, [&](size_t j, size_t) { return t.scale(j, 0); });
    } else {
        const Vec v = t.floats();
        Vec pv(v.size());
        for (size_t i = 0; i < pv.size(); i++) pv[i] = v[i / cols * cols + perm(i % cols)];
        l.f = Packed::from_rows(pv.data(), cout, cols, cols);
    }
    return l;
}

} // namespace tinyasrpp
