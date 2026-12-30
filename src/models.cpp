#include "models.h"
#include "unicode.h"

namespace tinyasrpp {
size_t Models::one_lang(std::string_view lang) const {
    lang = trim(lang);
    const auto &langs = asr.langs;
    std::string e;
    if (lang.empty()) e = "no language given: ";
    else if (lang.find_first_of(",; |+") != std::string_view::npos) e = "several languages given: ";
    else {
        for (size_t k = 0; k < langs.size(); k++) if (same_code(langs[k].code, lang)) return k;
        // a plain language whose variants the model has: the first of them
        for (size_t k = 0; k < langs.size(); k++) if (same_code(base_code(langs[k].code), lang)) return k;
        e = "this model does not have the language given: ";
    }
    e += "recognition is in exactly one, of this model's: ";
    for (size_t k = 0; k < langs.size(); k++) e += (k ? ", " : "") + langs[k].code;
    throw Error(e + ". To choose among several, call tinyasrpp_lid_detect first and pass its answer");
}

std::optional<float> Models::eou(const Vec &turn, size_t lang) const {
    const auto e = asr.encode_audio(turn, lang);
    return e ? asr.finished(*e, lang) : std::nullopt;
}

Compressed compress(const float *x, const uint8_t *voiced, size_t n, int64_t a) {
    Compressed r;
    size_t first = 0;
    while (first < n && !voiced[first]) first++;
    const auto keep = [&](size_t k) {
        r.x.insert(r.x.end(), x + k * FR, x + (k + 1) * FR);
        r.map.push_back(a + static_cast<int64_t>(k));
    };
    for (size_t i = 0; i < n;) {
        if (voiced[i]) { keep(i++); continue; }
        size_t j = i;
        while (j < n && !voiced[j]) j++;
        for (size_t k = i; k < j; k++) {
            const bool ok = i < first ? j - k <= 25 : j - i <= 40 || k - i < 20 || j - k <= 20;
            if (ok || (j == n && k - i < 20)) keep(k);
        }
        i = j;
    }
    r.x.resize(r.x.size() + TAIL);
    return r;
}

} // namespace tinyasrpp
