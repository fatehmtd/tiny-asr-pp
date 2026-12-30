// The rules upstream has unit tests for, and each kernel against plain arithmetic.
#include <array>
#include <atomic>
#include <cmath>
#include <random>
#include <thread>
#include <tuple>
#include "../src/context.h"
#include "../src/gzip.h"
#include "../src/lid.h"
#include "../src/models.h"
#include "../src/text.h"
#include "../src/unicode.h"
#include "check.h"

using namespace tinyasrpp;

static LangInfo lang(const char *code) { LangInfo l; l.code = code; return l; }

static std::string quotes(const std::string &s) {
    std::vector<W> ws(1);
    for (char c : s) if (c == ' ') ws.emplace_back(); else ws.back().w += c;
    std::string r;
    for (const W &w : balance_quotes(ws)) r += (r.empty() ? "" : " ") + w.w;
    return r;
}

static std::string cut(const char *s, Units mode) {
    W w;
    w.w = s;
    w.ts = {{0, 0.0}};
    std::string r;
    for (const W &u : units({w}, mode)) r += (u.join ? "|" : "") + u.w;
    return r;
}

static void text() {
    CHECK(quotes("Проект «Кто сверху") == "Проект Кто сверху");
    CHECK(quotes("Фильм Одиссея» собрал") == "Фильм Одиссея собрал");
    CHECK(quotes("фильм »Одиссея« собрал") == "фильм «Одиссея» собрал");
    CHECK(quotes("«Да», сказал он") == "«Да», сказал он");
    CHECK(quotes("сказал « да") == "сказал да");
    CHECK(cap("20th") == "20th" && cap("«привет»") == "«Привет»" && cap("ßa") == "SSa" && cap("") == "");
    CHECK(norm("«Привет, World»") == "приветworld" && norm("ΟΔΟΣ") == "οδος" && norm("ΣΑΣ.") == "σας");

    const LangInfo ru = lang("ru");
    CHECK(is_end("конец.»", ru) && is_end("да?", ru) && !is_end("так,", ru) && !is_end("", ru) && !is_end("»", ru));
    LangInfo zh = lang("zh"), km = lang("km");
    zh.ends = "。？！";
    zh.trim = "，、；：";
    km.full_stop = U'។';
    CHECK(is_end("好的。", zh) && !is_end("好的。", ru) && trim_trail("然后，", zh) == "然后");
    for (const char *w : {"идея", "идея.", "идея,", "идея;"}) CHECK(open_end(w, ru) && close(w, false, ru) == "идея..." && close(w, true, ru) == "идея.");
    for (const char *w : {"идея?", "идея!", "идея...", "идея…", "«идея?»"}) CHECK(!open_end(w, ru));
    for (const char *w : {"ទៅ", "ទៅ។"}) CHECK(!open_end(w, km));

    // languages whose model files do not declare their marks (docs/end-marks.md)
    struct Marks { const char *code, *word, *comma, *stop; };
    for (const Marks &m : {Marks{"ja", "です", "、", "。"}, {"ja-Hira", "です", "、", "。"}, {"yue", "係", "，", "。"}, {"as", "হয়", ",", "।"}, {"bn", "হয়", ",", "।"},
                           {"or", "ଅଟେ", ",", "।"}, {"pa", "ਹੈ", ",", "।"}, {"am", "ነው", "፣", "።"}, {"hy", "է", "՝", "։"}, {"my", "တယ်", "၊", "။"}}) {
        LangInfo l = lang(m.code);
        own_marks(l);
        const std::string word = m.word, full = word + m.stop;
        CHECK(is_end(full, l) && open_end(full, l) && open_end(word, l) && !is_end(word + m.comma, l));
        CHECK(with_full_stop(word, l) == full && with_full_stop(word + m.comma, l) == full);
        CHECK(close(full, true, l) == full && close(full, false, l) == word + "..." && !open_end(word + "?", l));
    }
    LangInfo ja = lang("ja"), gu = lang("gu");
    own_marks(ja);
    own_marks(gu); // writes a plain full stop
    CHECK(is_end("「はい。」", ja) && !is_end("「はい」", ja) && gu.full_stop == U'.' && gu.ends.empty());

    CHECK(cut("មកដល់", Units::Khmer) == "មក|ដល់" && cut("ម្មករ", Units::Khmer) == "ម្ម|ករ");
    CHECK(cut("我有iPhone 15。", Units::Char) == "我|有|iPhone |15。");
    CHECK(cut("word", Units::Char) == "word");

    CHECK(valid_utf8("aя好𝄞") && !valid_utf8("\xc0\x80") && !valid_utf8("\xed\xa0\x80") && !valid_utf8("\xe5\xa5") && !valid_utf8("\xf4\x90\x80\x80") && !valid_utf8("\x80"));
    CHECK(trim("\u3000 a b\n") == "a b" && trim(" ").empty());
    CHECK((split_whitespace("  a\u3000bc\n") == std::vector<std::string_view>{"a", "bc"}) && split_whitespace(" ").empty());
}

static void biasing() {
    // what a phrase adds in all: score per token if finished, else nothing
    const auto total = [](const ContextGraph &g, std::initializer_list<uint32_t> ids) {
        uint16_t s = 0;
        float sum = 0;
        for (uint32_t id : ids) { const auto [next, d] = g.step(s, id); s = next; sum += d; }
        return sum + g.finalize(s);
    };
    const ContextGraph g({{10, 20, 30}, {20, 40}, {10, 20, 30, 50, 60}}, 64, 1.5f);
    CHECK(total(g, {10, 20, 30, 99}) == 4.5f && total(g, {10, 20, 99}) == 0 && total(g, {10, 20}) == 0);
    CHECK(total(g, {10, 20, 40}) == 3.0f); // from one phrase into the other
    CHECK(total(g, {10, 20, 30, 50, 7}) == 4.5f && total(g, {10, 20, 30, 50, 60}) == 7.5f && total(g, {1, 10, 10, 20, 30}) == 4.5f);

    CHECK((encode_word({"<blk>", "\u2581Avias", "\u2581Avia", "sales", "a", "l", "e", "s"}, {1, 2, 3, 4, 5, 6, 7}, "Aviasales") == ContextGraph::Ids{2, 3}));
    const ContextGraph::Pieces pieces = {"<blk>", "\u2581the", "\u2581channel", "\u2581official", "\u2581hello", "\u2581video", "\u2581t", "iny", "as", "r", "\u2581z", "ap", "<eou>", "form", "er"};
    ContextGraph::Ids all;
    for (uint32_t i = 1; i < pieces.size(); i++) all.push_back(i);
    const auto found = extract_phrases(pieces, all, {{"TinyASR", 2.0f}, {"hello the official channel video about Zapformer https://t.me/test добрый", 1.0f}}, 10);
    CHECK((found == std::vector<std::string>{"TinyASR", "Zapformer"}));

    const ContextGraph::Pieces ru = {"<blk>", "\u2581a", "b", "\u2581д", "о", "б", "р", "ы", "й"};
    for (const char *s : {"", " ", "@", "@@@", "д", "д@а", "добрый день 🎉🚀🔥", "مرحبا بالعالم 中文 日本語 한국어 ខ្មែរ", "e\u0301xample\u200dtest", "https://t.me/канал/123 user@домен.рф", "a_b_c 1234567890 ---...!!!"}) {
        ContextGraph::from_texts(ru, {1, 2, 3, 4, 5, 6, 7, 8, 500}, {{s, 2.0f}, {s, 1.0f}}, NAN);
        ContextGraph::from_phrases(ru, {1, 2, 3, 4, 5, 6, 7, 8, 500}, {s}, INFINITY);
    }
    const auto one = ContextGraph::from_phrases(ru, {3, 4, 5, 6, 7, 8}, {"добрый"}, 0);
    CHECK(one && std::fabs(total(*one, {3, 4, 5, 6, 7, 8}) - 6 * 1.3f) < 1e-5f && one->step(0, 4000000000u).first == 0);
}

static void paragraphs() {
    const auto mk = [](std::string_view s) {
        std::vector<Word> ws;
        for (const auto w : split_whitespace(s)) ws.push_back({std::string(w), 0, 0.1f, false, 1});
        return ws;
    };
    CHECK((sentence_texts(mk("Мы используем т.е. обычную модель. Затем переходим дальше.")) == std::vector<std::string>{"Мы используем т.е. обычную модель.", "Затем переходим дальше."}));
    CHECK(split_sentences(mk("Ну... Да… Он сказал: «Нет.» И")).size() == 2 && split_sentences({}).empty());
    auto zh = mk("好的。 然后");
    zh.push_back({"\n", 0, 0, true, 1});
    zh[1].join = true;
    CHECK((sentence_texts(zh) == std::vector<std::string>{"好的。", "然后"}));

    // damaged headers
    const auto refused = [](const std::string &header, size_t extra) {
        std::string b("TPAR4\0\0\0", 8);
        for (int i = 0; i < 4; i++) b += static_cast<char>(header.size() >> (8 * i));
        b += header + std::string(extra, '\0');
        try { TinyPar(reinterpret_cast<const uint8_t *>(b.data()), b.size()); } catch (const Error &) { return true; }
        return false;
    };
    const std::string start = R"({"lang_list": ["unk"], "tau_pp": 0.34, "tau_nl": 0.45, "tensors": [{"name": "x", "dtype": "q4g64", "shape": [64, 64], )";
    CHECK(refused("", 0) && refused(R"({"lang_list":[],"tensors":[]})", 0) && refused(R"({"lang_list": ["unk")", 9));
    CHECK(refused(start + R"("n_packed": 2048, "n_scales": 0}]})", 2048) && refused(start + R"("n_packed": 2048, "n_scales": 128}]})", 9) && refused(start + R"("n_packed": 2048, "n_scales": 128}]})", 2176));
}

static void languages() {
    using Codes = LanguageId::Codes;
    const std::vector<std::string> l = {"en", "ru", "uk", "uz", "sr", "ku-Sorani", "ku-Kurmanji", "other"};
    const auto s = LanguageId::close_languages(l, std::vector<Codes>(8));
    const auto code = [&](const Vec &p, const Codes &c) { const auto r = LanguageId::pick(l, s, p, c); return r ? r->first : ""; };
    const Vec uk = {0.1f, 0.2f, 0.6f, 0, 0, 0, 0, 0.1f}, uz = {0.1f, 0, 0, 0.9f, 0, 0, 0, 0}, sr = {0, 0, 0, 0, 1, 0, 0, 0}, ku = {0, 0, 0, 0, 0, 0.7f, 0.3f, 0};
    CHECK(code(uk, {"en", "ru", "uk"}) == "uk" && code(uk, {"en", "ru"}) == "ru" && code(uk, {"en"}) == "en" && code(uk, {}) == "uk" && code(uk, {"xx"}).empty());
    CHECK(code({0, 0, 0, 0.1f, 0, 0, 0, 0.9f}, {}) == "uz");
    CHECK(code(uz, {"en", "uz-Cyrl"}) == "uz-Cyrl" && code(uz, {"en", "uz-Latn", "uz-Cyrl"}) == "uz-Latn" && code(sr, {"sr_latn", "en"}) == "sr_latn");
    CHECK(code(ku, {"ku"}) == "ku-Sorani" && code(ku, {"ku-Kurmanji", "ku-Sorani"}) == "ku-Sorani");
    const Vec p = LanguageId::limit(l, s, uk, {"ru", "en"});
    CHECK(std::fabs(p[1] - 0.8f) < 1e-6f && p[2] == 0 && LanguageId::limit(l, s, uk, {}) == uk && LanguageId::limit(l, s, uk, {"xx"}) == uk);
    const std::vector<std::string> m = {"id", "ms", "uz", "other"};
    const Vec q = LanguageId::limit(m, LanguageId::close_languages(m, {{"ms"}, {"id"}, {}, {}}), {0.3f, 0.5f, 0.1f, 0.1f}, {"ID"});
    CHECK(std::fabs(q[0] - 0.8f) < 1e-6f && std::fabs(q[3] - 0.2f) < 1e-6f);

    // a 440 Hz tone keeps its shape
    for (const uint32_t rate : {8000u, 44100u, 48000u}) {
        Vec x(rate / 4);
        for (size_t i = 0; i < x.size(); i++) x[i] = static_cast<float>(std::sin(2 * 3.14159265358979 * 440 * static_cast<double>(i) / rate));
        const Vec y = resample(x.data(), x.size(), rate);
        CHECK(y.size() == 4000);
        for (size_t i = 100; i < 3900; i++) CHECK(std::fabs(y[i] - std::sin(2 * 3.14159265358979 * 440 * static_cast<double>(i) / 16000)) < 0.01);
    }
}

static void cuts() {
    // 2 s of silence, speech, 3 s of silence, speech, 2 s of silence
    std::vector<uint8_t> v;
    for (auto [n, on] : {std::pair{50, 0}, {5, 1}, {75, 0}, {5, 1}, {50, 0}}) v.insert(v.end(), static_cast<size_t>(n), static_cast<uint8_t>(on));
    const Compressed c = compress(Vec(v.size() * FR).data(), v.data(), v.size(), 100);
    CHECK(c.map.size() == 25 + 5 + 40 + 5 + 40 && c.x.size() == c.map.size() * FR + TAIL);
    CHECK(c.map.front() == 125 && c.map[25] == 150 && c.map[30 + 20] == 100 + 55 + 55);
}

// m x n product, by definition
static Vec product(const Vec &a, size_t m, const Vec &w, size_t n, size_t k, const Vec &b) {
    Vec r;
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++) {
            double s = b[j];
            for (size_t p = 0; p < k; p++) s += static_cast<double>(a[i * k + p]) * w[j * k + p];
            r.push_back(static_cast<float>(s));
        }
    return r;
}

static void near(const Vec &a, const Vec &b, float eps) {
    CHECK(a.size() == b.size());
    float worst = 0;
    for (size_t i = 0; i < a.size(); i++) worst = std::fmax(worst, std::fabs(a[i] - b[i]));
    if (!(worst <= eps)) std::fprintf(stderr, "worst difference %g, allowed %g\n", static_cast<double>(worst), static_cast<double>(eps));
    CHECK(worst <= eps);
}

static void kernels() {
    std::mt19937 rng(1);
    const auto real = [&] { return static_cast<float>(static_cast<double>(rng() % 20001) / 10000.0 - 1.0); };
    for (size_t m : {1, 2, 3, 5, 6, 9, 70})
        for (size_t n : {1, 8, 15, 16, 24, 37})
            for (size_t k : {16, 64, 128}) {
                Vec a(m * k), b(n), w(n * k), s(n * k / 16);
                for (float &v : a) v = real();
                for (float &v : b) v = real();
                for (float &v : w) v = real();
                for (float &v : s) v = 0.01f + 0.001f * std::fabs(real());
                near(gemm(a.data(), m, Packed::from_rows(w.data(), n, k, k), b.data()), product(a, m, w, n, k, b), 1e-4f);
                for (int bits : {4, 8}) for (size_t g : {size_t{16}, k}) {
                    std::vector<int> q(n * k);
                    for (int &v : q) v = static_cast<int>(rng() % (bits == 4 ? 16 : 255)) - (bits == 4 ? 8 : 127);
                    const auto code = [&](size_t j, size_t p) { return q[j * k + p]; };
                    const auto scale = [&](size_t j, size_t c) { return s[j * (k / g) + c]; };
                    for (size_t j = 0; j < n; j++) for (size_t p = 0; p < k; p++) w[j * k + p] = static_cast<float>(code(j, p)) * scale(j, p / g);
                    const Vec want = product(a, m, w, n, k, b);
                    float size = 0; // activations have 7 bits: within half a step of the largest one, per weight
                    for (float v : w) size = std::fmax(size, std::fabs(v));
                    near(Quant(n, k, g, bits == 4, code, scale).gemm(a.data(), m, b.data()), want, size * static_cast<float>(k) / 254);
                    if (bits == 8 && g == k) near(QuantF(n, k, code, [&](size_t j) { return s[j]; }).gemm(a.data(), m, b.data()), want, size * static_cast<float>(k) * 1e-4f);
                }
            }
    // attention: big enough for the int8 version, sizes that need padding, one head out of a wider row
    {
        const size_t rows = 131, tk = 150, dh = 48, stride = 60, col = 7;
        Vec q(rows * dh), att(rows * tk), kv(tk * stride), kd(tk * dh), vd(dh * tk);
        for (Vec *v : {&q, &att, &kv}) for (float &x : *v) x = real();
        for (size_t t = 0; t < tk; t++) for (size_t i = 0; i < dh; i++) kd[t * dh + i] = vd[i * tk + t] = kv[t * stride + col + i];
        near(attn_qk(q.data(), rows, kv, tk, dh, stride, col), product(q, rows, kd, tk, dh, Vec(tk)), 0.1f);
        near(attn_wv(att.data(), rows, tk, kv, dh, stride, col), product(att, rows, vd, dh, tk, Vec(dh)), 0.15f);
    }
    // broken audio must not be undefined behaviour
    Vec a(32, NAN);
    a[3] = INFINITY;
    a[17] = 1e-45f;
    Quant(8, 16, 16, false, [](size_t, size_t) { return 1; }, [](size_t, size_t) { return 1.0f; }).gemm(a.data(), 2, nullptr);

    for (float x = -80; x < 80; x += 0.37f) CHECK(std::fabs(exp_f(x) / std::exp(x) - 1) < 1e-4f && std::fabs(ln_f(std::exp(x)) - x) < 1e-6f * (1 + std::fabs(x)));
    for (size_t n : {1, 7, 8, 16, 19, 100}) {
        Vec x(n), y(n), o(n);
        for (float &v : x) v = 5 * real();
        for (float &v : y) v = 5 * real();
        Vec want(n);
        const auto each = [&](auto f) { for (size_t i = 0; i < n; i++) want[i] = f(x[i], y[i]); };
        const Loops &l = loops();
        each([](float a, float b) { return a / (1 + std::exp(-b)); });
        l.mul_sigmoid(o.data(), x.data(), y.data(), n); near(o, want, 1e-3f);
        each([](float a, float b) { return a * std::tanh(b); });
        l.mul_tanh(o.data(), x.data(), y.data(), n); near(o, want, 1e-3f);
        each([](float a, float b) { return std::tanh(a + b); });
        l.tanh_add(o.data(), x.data(), y.data(), n); near(o, want, 1e-3f);
        each([](float a, float) { return std::log1p(std::exp(a - 4)) - 0.08f * a - 0.035f; });
        o = x; l.swoosh(o.data(), n, 4, 0.035f); near(o, want, 1e-3f);
        each([](float a, float) { return std::log1p(std::exp(4 * a - 1)) / 4 - 0.08f * a - 0.07831542f; });
        o = x; l.swash(o.data(), n); near(o, want, 1e-3f);
        each([](float a, float) { return a / (1 + std::exp(-a)); });
        o = x; l.silu(o.data(), n); near(o, want, 1e-3f);
        each([](float a, float) { return 1 / (1 + std::exp(-a)); });
        o = x; l.sigmoid(o.data(), n); near(o, want, 1e-3f);
        CHECK(std::fabs(l.sum_sq(x.data(), n) - l.sum_diff_sq(x.data(), Vec(n).data(), n)) < 1e-6f * l.sum_sq(x.data(), n) + 1e-6f);
        each([](float a, float) { return a / 2 * (1 + std::erf(a / std::sqrt(2.0f))); });
        o = x; l.gelu(o.data(), n); near(o, want, 1e-3f);
        double mean = 0, var = 0;
        for (float v : x) mean += v / static_cast<double>(n);
        for (float v : x) var += (v - mean) * (v - mean) / static_cast<double>(n);
        each([&](float a, float b) { return static_cast<float>((a - mean) / std::sqrt(var + 1e-5) * b + b); });
        o = x; l.layer_norm(o.data(), n, y.data(), y.data()); near(o, want, 1e-3f);
        float s = 0, d = 0;
        for (size_t i = 0; i < n; i++) { s += std::exp(x[i]); d += (x[i] - y[i]) * (x[i] - y[i]); }
        each([&](float a, float) { return std::exp(a) / s; });
        o = x; l.softmax(o.data(), n); near(o, want, 1e-3f);
        CHECK(std::fabs(l.sum_diff_sq(x.data(), y.data(), n) - d) < 1e-3f * d + 1e-5f);
        const float *wp[2] = {x.data(), y.data()}, *xp[2] = {y.data(), y.data()};
        each([](float a, float b) { return 0.5f + a * b + b * b; });
        l.taps(o.data(), Vec(n, 0.5f).data(), wp, xp, 2, n); near(o, want, 1e-4f);
    }
    Vec w(2 * 3 * 16), x(3 * 8), o(8), want(8);
    for (float &v : w) v = real();
    for (float &v : x) v = real();
    for (size_t g = 0; g < 2; g++) for (size_t l = 0; l < 4; l++) {
        float s = 0;
        for (size_t t = 0; t < 3; t++) for (size_t i = 0; i < 4; i++) s += w[(g * 3 + t) * 16 + i * 4 + l] * x[t * 8 + g * 4 + i];
        want[g * 4 + l] = std::fmax(s, 0.0f);
    }
    loops().dec_conv(w.data(), x.data(), 8, 3, o.data());
    near(o, want, 1e-3f);
}

// Every x86 level has the bits of the definition: exact integer sums, then one product and one sum per group.
static void same_bits() {
    if (path() != Path::X86 && path() != Path::Scalar) return;
    std::mt19937 rng(3);
    const auto real = [&] { return static_cast<float>(static_cast<double>(rng() % 20001) / 10000.0 - 1.0); };
    for (const auto &size : {std::array<size_t, 3>{8, 64, 64}, {19, 128, 64}, {40, 512, 64}, {13, 512, 512}, {24, 96, 32}, {7, 32, 16}, {70, 1152, 1152}, {9, 160, 80}, {21, 48, 48}})
        for (size_t m = 1; m < 14; m++) for (bool int4 : {true, false}) {
            const size_t n = size[0], k = size[1], g = size[2];
            Vec a(m * k), b(n), s(n * (k / g));
            std::vector<int> w(n * k);
            for (float &v : a) v = rng() % 50 ? 3 * real() : 0.0f;
            for (float &v : b) v = real();
            for (float &v : s) v = 0.01f + 0.05f * std::fabs(real());
            // the ends of the range often: where 16-bit sums would overflow
            for (int &v : w) { const int top = int4 ? 8 : 128; v = rng() % 3 ? static_cast<int>(rng() % 2) * (2 * top - 1) - top : static_cast<int>(rng() % static_cast<unsigned>(2 * top)) - top; }
            for (size_t p = 0; p < k; p++) if (m > 6) a[p] = p % 8 < 4 ? 1.0f : -1.0f;
            const Vec got = Quant(n, k, g, int4, [&](size_t j, size_t p) { return w[j * k + p]; }, [&](size_t j, size_t c) { return s[j * (k / g) + c]; }).gemm(a.data(), m, b.data());
            for (size_t r = 0; r < m; r++) for (size_t j = 0; j < n; j++) {
                float f = 0;
                for (size_t c = 0; c < k / g; c++) {
                    float max = 0;
                    for (size_t p = c * g; p < (c + 1) * g; p++) max = std::fmax(max, std::fabs(a[r * k + p]));
                    int d = 0;
                    for (size_t p = c * g; p < (c + 1) * g; p++) d += static_cast<int>(std::round(a[r * k + p] * (max > 0 ? 127 / max : 0))) * w[j * k + p] * (int4 ? 16 : 1);
                    f += static_cast<float>(d) * (max / 127 * (int4 ? s[j * (k / g) + c] / 16 : s[j * (k / g) + c]));
                }
                CHECK(got[r * n + j] == f + b[j]);
            }
        }
    if (loops().quant16) return; // NEON fuses
    for (size_t m = 1; m < 14; m++) for (size_t n : {5, 16, 37, 150}) {
        const size_t k = 100;
        Vec a(m * k), b(n), w(n * k), s(n);
        std::vector<int> q(n * k);
        for (float &v : a) v = real();
        for (float &v : b) v = real();
        for (float &v : w) v = real();
        for (float &v : s) v = 0.01f + std::fabs(real());
        for (int &v : q) v = static_cast<int>(rng() % 256) - 128;
        const Vec x = gemm(a.data(), m, Packed::from_rows(w.data(), n, k, k), b.data());
        const Vec y = QuantF(n, k, [&](size_t j, size_t p) { return q[j * k + p]; }, [&](size_t j) { return s[j]; }).gemm(a.data(), m, b.data());
        for (size_t r = 0; r < m; r++) for (size_t j = 0; j < n; j++) {
            float f = b[j], e = m > 8 ? b[j] : 0;
            for (size_t p = 0; p < k; p++) {
                f += a[r * k + p] * w[j * k + p];
                const float v = static_cast<float>(q[j * k + p]);
                e += a[r * k + p] * (m > 8 ? v * s[j] : v);
            }
            CHECK(x[r * n + j] == f && y[r * n + j] == (m > 8 ? e : b[j] + e * s[j]));
        }
    }
}

static void threads() {
    // every task once, nested steps inside, an exception reaches the caller and the threads still work after it
    const par::HostFor host = [](void *, size_t n, par::Task f, void *ctx) {
        std::vector<std::thread> v;
        for (size_t i = 0; i < n; i++) v.emplace_back(f, ctx, i);
        for (std::thread &t : v) t.join();
    };
    const par::HostFor lazy = [](void *, size_t n, par::Task f, void *ctx) { for (size_t i = 1; i <= n; i++) f(ctx, i); };
    par::Exec own(4), hosts(host, nullptr, 4), bad(lazy, nullptr, 4);
    for (par::Exec *e : {&own, &hosts}) {
        const par::Pass pass(e);
        for (size_t n : {1, 2, 7, 60, 2, 60}) {
            std::vector<std::atomic<int>> hits(n);
            par::each(n, SIZE_MAX, [&](size_t i) { CHECK(n == 1 || par::threads() == 1); par::each(3, SIZE_MAX, [&](size_t j) { hits[i] += static_cast<int>(j); }); });
            for (auto &h : hits) CHECK(h == 3);
        }
        bool thrown = false;
        try { par::each(9, SIZE_MAX, [](size_t i) { if (i == 8) throw Error("x"); }); } catch (const Error &) { thrown = true; }
        CHECK(thrown && par::threads() == 4);
    }
    {
        const par::Pass pass(&bad);
        bool thrown = false;
        try { par::each(9, SIZE_MAX, [](size_t i) { CHECK(i < 9); }); } catch (const Error &) { thrown = true; }
        CHECK(thrown);
    }

    // the products have the same bits however they are split
    std::mt19937 rng(4);
    const auto real = [&] { return static_cast<float>(static_cast<double>(rng() % 20001) / 10000.0 - 1.0); };
    for (const auto &[rows, outs, dim, group, four] : {std::tuple<size_t, size_t, size_t, size_t, bool>{1, 2075, 512, 512, false}, {5, 2048, 512, 512, false}, {16, 1533, 512, 64, true}, {300, 767, 256, 64, true}, {77, 384, 128, 128, false}}) {
        const size_t m = rows, n = outs, k = dim, g = group;
        Vec a(m * k), b(n), s(n * (k / g)), w(n * k);
        std::vector<int> q(n * k);
        for (float &v : a) v = real();
        for (float &v : b) v = real();
        for (float &v : w) v = real();
        for (float &v : s) v = 0.01f + std::fabs(real());
        for (int &v : q) v = static_cast<int>(rng() % 16) - 8;
        const auto code = [&](size_t j, size_t p) { return q[j * k + p]; };
        const Quant x(n, k, g, four, code, [&](size_t j, size_t c) { return s[j * (k / g) + c]; });
        const QuantF y(n, k, code, [&](size_t j) { return s[j]; });
        const Packed z = Packed::from_rows(w.data(), n, k, k);
        const auto all = [&] { return std::array<Vec, 3>{x.gemm(a.data(), m, b.data()), y.gemm(a.data(), m, b.data()), gemm(a.data(), m, z, b.data())}; };
        const auto one = all();
        const par::Pass pass(&own);
        CHECK(all() == one);
    }
}

// "abc" 300 times, as `gzip` compresses it
static void gzip() {
    const std::vector<uint8_t> body{0x4b, 0x4c, 0x4a, 0x4e, 0x1c, 0x45, 0xa3, 0x68, 0x14, 0x0d, 0x1c, 0x02, 0x00, 0x45, 0x29, 0x43, 0x26, 0x84, 0x03, 0x00, 0x00};
    const auto file = [&](uint8_t flags, const std::string &extra) {
        std::vector<uint8_t> b{0x1f, 0x8b, 8, flags, 0, 0, 0, 0, 0, 3};
        b.insert(b.end(), extra.begin(), extra.end());
        b.insert(b.end(), body.begin(), body.end());
        return b;
    };
    const auto opens = [](const std::vector<uint8_t> &b) {
        const std::vector<uint8_t> exact(b); // its end is the end of the memory, for ASan
        try {
            const Bytes r = gunzip(exact.data(), exact.size());
            CHECK(r.n == 900);
            for (size_t i = 0; i < r.n; i++) CHECK(r.p[i] == "abc"[i % 3]);
            return true;
        } catch (const Error &) {
            return false;
        }
    };
    const std::vector<uint8_t> good = file(0, "");
    using namespace std::string_literals;
    CHECK(is_gzip(good.data(), good.size()) && !is_gzip(good.data(), 1) && !is_gzip(nullptr, 0));
    CHECK(opens(good) && opens(file(8, "a.tzf\0"s)) && opens(file(16, "\0"s)) && opens(file(4 | 8 | 16 | 2, "\2\0xya\0b\0cc"s)));
    CHECK(!opens(file(0x20, "")) && !opens(file(8, std::string(5, 'a'))) && !opens(file(4, "\xff\xff"s)));
    for (size_t n = 0; n < good.size(); n++) CHECK(!opens({good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n)}));
    for (size_t i = 0; i < good.size() * 8; i++) { // every bit; the date, the level and the system do not matter
        std::vector<uint8_t> b = good;
        b[i / 8] ^= static_cast<uint8_t>(1u << i % 8);
        if (i / 8 < 4 || i / 8 > 9) opens(b); // right or refused
        else CHECK(opens(b));
    }
    std::vector<uint8_t> b = good;
    b.push_back(0);
    CHECK(!opens(b));
    b = good;
    b[b.size() - 6] ^= 1; // the checksum
    CHECK(!opens(b));
}

int main() {
    gzip();
    text();
    biasing();
    paragraphs();
    languages();
    cuts();
    kernels();
    same_bits();
    threads();
    std::printf("ok, kernels: %s\n", kernels_name());
}
