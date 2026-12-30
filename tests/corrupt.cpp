// A damaged model file is refused or still runs, but never crashes. Build with ASan and UBSan for it to mean anything.
//   corrupt MODEL.tzf[.gz]|tinylid.bin[.gz]|tinypar.tpar ROUNDS [SEED]
#include <algorithm>
#include <tinyasrpp.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>
#include "../src/gzip.h"
#include "../src/tinypar.h"
#include "check.h"

// Loads the bytes and, if they pass as a model, uses it.
static bool run(const std::vector<uint8_t> &b, bool language = false) {
    if (language || (b.size() > 4 && !std::memcmp(b.data(), "TLID", 4))) {
        tinyasrpp_lid *m = tinyasrpp_lid_load(b.data(), b.size());
        if (!m) return false;
        std::vector<float> x(16000, 0.01f), p(tinyasrpp_lid_num_languages(m));
        char lang[32];
        CHECK(tinyasrpp_lid_predict(m, x.data(), x.size(), 16000, 0, p.data()) == 0);
        tinyasrpp_lid_detect(m, x.data(), x.size(), "en,ru", lang, sizeof lang, nullptr);
        tinyasrpp_lid_free(m);
        return true;
    }
    if (b.size() > 4 && !std::memcmp(b.data(), "TPAR", 4)) try {
        std::vector<tinyasrpp::Word> ws;
        for (int i = 0; i < 700; i++) ws.push_back({i % 7 == 6 ? "end." : "Word", 0, 0, false, 1});
        CHECK(tinyasrpp::TinyPar(b.data(), b.size()).format({ws}, "en").size() >= ws.size());
        return true;
    } catch (const tinyasrpp::Error &) {
        return false;
    }
    char err[200] = "";
    tinyasrpp_models *m = tinyasrpp_load(b.data(), b.size(), err, sizeof err);
    CHECK((m == nullptr) == (err[0] != '\0'));
    if (!m) return false;
    static std::vector<float> x;
    if (x.empty()) for (int i = 0; i < 16000; i++) x.push_back(0.1f * std::sin(static_cast<float>(i * i) * 1e-4f));
    tinyasrpp_file *f = tinyasrpp_file_new(m, tinyasrpp_lang(m, 0), 2, err, sizeof err);
    if (f) {
        tinyasrpp_file_push(f, x.data(), x.size(), 1);
        tinyasrpp_file_finish(f, 0);
        while (tinyasrpp_file_next(f)) {}
        tinyasrpp_file_free(f);
    }
    tinyasrpp_free(m);
    return true;
}

int main(int argc, char **argv) {
    CHECK(argc >= 3);
    std::ifstream in(argv[1], std::ios::binary);
    const std::vector<uint8_t> good{std::istreambuf_iterator<char>(in), {}};
    std::mt19937 rng(argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1);
    const bool language = tinyasrpp::is_gzip(good.data(), good.size()) && !std::memcmp(tinyasrpp::gunzip(good.data(), good.size()).p.get(), "TLID", 4);
    CHECK(good.size() > 100 && run(good, language));
    for (size_t n : {size_t{0}, size_t{3}, size_t{4}, size_t{9}, size_t{200}, good.size() / 2, good.size() - 1}) CHECK(!run({good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n)}, language));
    // where the settings and the names of tensors are: damage there does the most
    std::vector<size_t> names;
    for (const char *s : {"n_scales", "n_packed", "shape", "lang_list", "encoder", "decoder", "joiner", "eou_head", "lang", "dim", "kernel", "chunk", "context", "vad_"})
        for (auto at = good.cbegin(); (at = std::search(at, good.cend(), s, s + std::strlen(s))) != good.end(); ++at) names.push_back(static_cast<size_t>(at - good.begin()));
    for (size_t i = 0; i < 600; i += 20) names.push_back(i); // tinylid has no names, but its sizes come first
    int loaded = 0;
    const int rounds = std::atoi(argv[2]);
    for (int i = 0; i < rounds; i++) {
        std::vector<uint8_t> b = good;
        for (unsigned k = rng() % 3 + 1; k > 0; k--) {
            const size_t at = rng() % 8 ? names[rng() % names.size()] + rng() % 96 : rng() % b.size();
            if (at < b.size()) b[at] = static_cast<uint8_t>(rng() % 3 == 0 ? rng() : rng() % 2 ? b[at] ^ (1u << rng() % 8) : 0xff * (rng() % 2));
        }
        loaded += run(b, language);
    }
    std::printf("ok: %d of %d damaged files still loaded\n", loaded, rounds);
}
