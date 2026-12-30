// Prints what is said in a recording, piece by piece, with the time each piece starts.
//   recording en-ru-uk.tzf en speech.wav
#include <tinyasrpp.h>
#include "common.h"

int main(int argc, char **argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: recording MODEL.tzf LANGUAGE SPEECH.wav\n"); return 2; }
    char err[256];
    tinyasrpp_models *models = tinyasrpp_load_file(argv[1], err, sizeof err);
    if (!models) { std::fprintf(stderr, "%s\n", err); return 1; }
    tinyasrpp_set_threads(models, 4);
    tinyasrpp_file *file = tinyasrpp_file_new(models, argv[2], 0, err, sizeof err);
    if (!file) { std::fprintf(stderr, "%s\n", err); return 1; }

    const auto show = [&] {
        while (const char *words = tinyasrpp_file_next(file)) {
            const char *start = std::strstr(words, "\"start\":"); // none: the piece has no words
            if (start) std::printf("%7.2f  %s\n", std::atof(start + 8), text_of(words).c_str());
        }
    };
    // One second at a time: a program that reads as it goes need not hold a long recording in memory. All of it counts as
    // speech here; with a speech detector, pass 0 for the silent parts and the library skips them.
    const auto audio = read_wav(argv[3]);
    for (size_t at = 0; at < audio.size(); at += 16000) {
        tinyasrpp_file_push(file, &audio[at], std::min<size_t>(16000, audio.size() - at), 1);
        show();
    }
    tinyasrpp_file_finish(file, 1);
    show();

    tinyasrpp_file_free(file);
    tinyasrpp_free(models);
}
