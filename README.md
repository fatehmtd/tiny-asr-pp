# tinyasrpp

On-device speech recognition as a C++17 library with a C API. It is a port of
[tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush, which is written in Rust, and runs the same models with the
same results, apart from [a few differences](#differences-from-tinyasr). It needs nothing but a C++ compiler and CMake.

- Transcribes recordings and live audio, with punctuation, word times and confidences.
- 38 models of 35 to 50 MB cover [73 languages](docs/models.md).
- Identifies the spoken language, splits text into paragraphs, and favours names and terms you give it.
- Runs on the CPU. On an Apple M3 Pro in low power mode, an 81 s recording takes 1.3 s on one thread and 0.6 s on four with
  its pauses marked as silence, and up to 2.4 s and 0.9 s with all of it marked as speech. The Rust library is as fast.
- Needs about 70 MB of memory for a short clip, up to 260 MB for a long recording, and up to 400 MB for live audio. That
  is no more than the Rust library.
- Uses NEON, `sdot` and `smmla` on ARM64, and AVX2, AVX-VNNI and AVX-512 VNNI on x86-64, picked when it runs.

**It contains no speech detector (VAD).** You tell it which audio is speech, because programs that need speech
recognition often run a detector already, and a second one costs time and may disagree with the first.

## Try it

```sh
cmake -B build && cmake --build build
tools/fetch_test_data.sh en-ru-uk.tzf            # downloads and unpacks one model into .ref/models
build/recording .ref/models/en-ru-uk.tzf en tests/golden/en.wav
```

```
   0.00  The scenes are displayed on the pyramids, and the different pyramids are lit up.
```

| Example | Shows |
|---|---|
| [recording.cpp](examples/recording.cpp) | a recording, piece by piece |
| [live.cpp](examples/live.cpp) | live audio, with text that updates while someone speaks |
| [language.cpp](examples/language.cpp) | finding the language first |
| [transcribe.cpp](examples/transcribe.cpp) | a command-line tool with every option, which prints JSON |

They read 16 kHz mono WAV files. To convert a file: `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.

## Use it in your project

```cmake
include(FetchContent)
FetchContent_Declare(tinyasrpp GIT_REPOSITORY https://github.com/fatehmtd/tiny-asr-pp.git GIT_TAG v0.1.0)
FetchContent_MakeAvailable(tinyasrpp)
target_link_libraries(app PRIVATE tinyasrpp::tinyasrpp)
```

`add_subdirectory` works too, and so does `find_package(tinyasrpp 0.1)` after `cmake --install`.

```c
#include <stdio.h>
#include <tinyasrpp.h>

/* samples: mono float, 16 kHz, from -1 to 1 */
int transcribe(const float *samples, size_t count) {
    char err[256];
    tinyasrpp_models *models = tinyasrpp_load_file("en-ru-uk.tzf", err, sizeof err);
    if (!models) { fprintf(stderr, "%s\n", err); return 1; }
    tinyasrpp_file *file = tinyasrpp_file_new(models, "en", 0, err, sizeof err);
    if (!file) { fprintf(stderr, "%s\n", err); tinyasrpp_free(models); return 1; }

    tinyasrpp_file_push(file, samples, count, 1);      /* 1: this audio is speech */
    tinyasrpp_file_finish(file, 1);                    /* 1: the speaker has finished */
    const char *words;
    while ((words = tinyasrpp_file_next(file))) puts(words);

    tinyasrpp_file_free(file);
    tinyasrpp_free(models);
    return 0;
}
```

Each line is a JSON array of words:

```json
[{"text":"The","start":0.00,"end":0.08,"confidence":0.555},{"text":"scenes","start":0.08,"end":0.56,"confidence":0.080}]
```

## Documentation

- [Guide](docs/guide.md): speech flags, live events, phrases, paragraphs, languages, threads, building
- [Models](docs/models.md): which file has which language, and what to watch for
- [include/tinyasrpp.h](include/tinyasrpp.h): every function
- [Contributing](CONTRIBUTING.md): source layout, tests, comparing with the Rust library

## Status

Version 0.1.0, the first release: see the [changelog](CHANGELOG.md). Until 1.0, a new minor version (0.2) may change the
API. Patch versions (0.1.1) will not.

| | Built | Tested |
|---|---|---|
| macOS on ARM64 | yes | yes, against the Rust library with the same end marks, byte for byte |
| macOS on x86-64 | yes | under Rosetta: plain C++ and AVX2 |
| Android on ARM64 | yes, NDK 23 and 28 | yes, on an emulator with Android 13 |
| Android on 32-bit ARM and x86-64 | yes, NDK 23 and 28 | no |
| Linux, Windows | set up in [CI](.github/workflows/ci.yml) | not yet |
| AVX-VNNI, AVX-512 | yes | with emulated instructions, not on such a CPU |
| iOS | not tried | no |

## Differences from tinyasr

Ported from commit `c2e03f26` (2026-12-29).

- No Silero speech detector: `push` takes a speech flag, and `finish` takes whether the utterance is complete.
- Sentences in Japanese, Cantonese, Bengali and six other languages no longer end in two marks, such as `。.`:
  [the problem and the fix](docs/end-marks.md).
- Words have a `confidence`, and phrases to favour can be set from C.
- Functions start with `tinyasrpp_`, because their arguments differ from upstream's.
- Left out: WebAssembly, SIMD for 32-bit ARM and for x86 without AVX2 (plain C++ runs there), model formats before TZF3.

## Licence and credits

Apache License 2.0, like tinyasr: see [LICENSE](LICENSE). The code is a port of tinyasr by dkaraush.

- **Models** are not in this repository. They belong to tinyasr and have the same licence. Its authors trained them mainly
  on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0), and the Uzbek model together with
  [kotib.ai](https://kotib.ai/).
- **Test clips** in `tests/golden` are from [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC BY 4.0),
  unchanged.
