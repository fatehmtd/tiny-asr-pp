// Finds out which of a model's languages is spoken, then transcribes in that language.
//   language tinylid.bin en-ru-uk.tzf speech.wav
#include <tinyasrpp.h>
#include "common.h"

int main(int argc, char **argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: language tinylid.bin MODEL.tzf SPEECH.wav\n"); return 2; }
    char err[256];
    tinyasrpp_models *models = tinyasrpp_load_file(argv[2], err, sizeof err);
    if (!models) { std::fprintf(stderr, "%s\n", err); return 1; }
    const auto bytes = read_file(argv[1]);
    tinyasrpp_lid *lid = tinyasrpp_lid_load(bytes.data(), bytes.size());
    if (!lid) { std::fprintf(stderr, "%s: not a language identification model\n", argv[1]); return 1; }

    std::string candidates;
    for (uint32_t i = 0; i < tinyasrpp_lang_count(models); i++) candidates += std::string(i ? "," : "") + tinyasrpp_lang(models, i);

    // The first 30 s are used. They should be speech: music and silence mislead it.
    const auto audio = read_wav(argv[3]);
    char lang[32];
    float p = 0;
    if (tinyasrpp_lid_detect(lid, audio.data(), audio.size(), candidates.c_str(), lang, sizeof lang, &p) != 1) {
        std::fprintf(stderr, "no audio, or none of %s is known\n", candidates.c_str());
        return 1;
    }
    std::printf("%s (%.0f%% among %s)\n", lang, 100.0 * static_cast<double>(p), candidates.c_str());

    tinyasrpp_file *file = tinyasrpp_file_new(models, lang, 0, err, sizeof err);
    if (!file) { std::fprintf(stderr, "%s\n", err); return 1; }
    tinyasrpp_file_push(file, audio.data(), audio.size(), 1);
    tinyasrpp_file_finish(file, 1);
    while (const char *words = tinyasrpp_file_next(file)) std::printf("%s\n", text_of(words).c_str());

    tinyasrpp_file_free(file);
    tinyasrpp_lid_free(lid);
    tinyasrpp_free(models);
}
