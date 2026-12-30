<p align="center"><img src="docs/assets/banner.svg" alt="tinyasrpp: speech recognition that ships inside your app" width="100%"></p>

<p align="center">
<a href="https://github.com/fatehmtd/tiny-asr-pp/actions/workflows/ci.yml"><img src="https://github.com/fatehmtd/tiny-asr-pp/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/fatehmtd/tiny-asr-pp/releases"><img src="https://img.shields.io/github/v/release/fatehmtd/tiny-asr-pp?color=0ea5e9" alt="Release"></a>
<img src="https://img.shields.io/badge/C%2B%2B-17-0ea5e9" alt="C++17">
<img src="https://img.shields.io/badge/API-C-0ea5e9" alt="C API">
<img src="https://img.shields.io/badge/dependencies-none-14b8a6" alt="No dependencies">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-14b8a6" alt="Apache 2.0"></a>
</p>

**Live and recorded speech to text in 73 languages, on the device, on the CPU.** One small C++17 library with a plain C
API. No cloud, no Python, no runtime to install, nothing to link but itself.

It is a native port of [tinyasr](https://github.com/dkaraush/tinyasr): the same models, and output verified byte for byte
against the original Rust engine.

| 73 languages | 0.66 MB | 62× real time | 102 MB RAM | 0 dependencies |
|:---:|:---:|:---:|:---:|:---:|
| in 38 models of 35 to 50 MB | the whole library | on one core, 140× on four | for an 81 s recording | C++17 and CMake |

<sub>Apple M3 Pro in low power mode, English, pauses marked as silence. [All measurements](#performance)</sub>

## What you get

- **Live transcription** that updates while someone speaks, then commits final sentences.
- **Recordings** of any length, decoded piece by piece with full context.
- **Text that is ready to show**: punctuation, capitals, paragraphs, and a time and confidence for every word.
- **End-of-turn detection**: the probability that the speaker has finished, for voice assistants that need to know when to
  answer.
- **Your vocabulary**: pass names and terms, and "town of Centra" becomes "town of Sintra".
- **Language identification** from a 4 MB model.
- **Your speech detector, not ours.** You say which audio is speech. If your app already runs a VAD, it does not pay for a
  second one that disagrees with the first.

## Quick start

```sh
git clone https://github.com/fatehmtd/tiny-asr-pp.git && cd tiny-asr-pp
cmake -B build && cmake --build build --config Release
tools/fetch_test_data.sh en-ru-uk.tzf            # one model, unpacked into .ref/models
build/live .ref/models/en-ru-uk.tzf en tests/golden/en.wav
```

```
  0.70  so far   The scenes are still
  1.30  so far   The scenes are displayed on the bottom.
  2.00  so far   The scenes are displayed on the pyramids.
  ...
  4.32  final    The scenes are displayed on the pyramids, and the different pyramids are lit up.
```

More to copy from: [a recording](examples/recording.cpp), [live audio](examples/live.cpp),
[finding the language](examples/language.cpp), and [a command-line tool](examples/transcribe.cpp) with every option.

## In your project

```cmake
include(FetchContent)
FetchContent_Declare(tinyasrpp GIT_REPOSITORY https://github.com/fatehmtd/tiny-asr-pp.git GIT_TAG v0.1.1)
FetchContent_MakeAvailable(tinyasrpp)
target_link_libraries(app PRIVATE tinyasrpp::tinyasrpp)
```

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

```json
[{"text":"The","start":0.00,"end":0.08,"confidence":0.555},{"text":"scenes","start":0.08,"end":0.56,"confidence":0.080}]
```

`add_subdirectory` works too, and so does `find_package(tinyasrpp 0.1)` after `cmake --install`.

## How it works

```mermaid
flowchart LR
    A[16 kHz audio] --> B[Filterbank]
    V[Your speech flags] --> S
    B --> E["Encoder<br/>Zipformer2 or Zapformer"]
    E --> D["Transducer<br/>beam search"]
    P[Your vocabulary] --> D
    D --> S["Sentences<br/>pauses, end of turn"]
    S --> T[Words, times, confidence]
```

- **Quantized end to end.** INT4 model files run on hand-written integer kernels: NEON, `sdot` and `smmla` on ARM64; AVX2,
  AVX-VNNI and AVX-512 VNNI on x86-64. The CPU is probed at run time, so one binary fits all, with no special flags.
- **Deterministic.** Multiply-adds are never fused behind your back, and one thread or eight give the same result.
- **Two passes for live audio.** A streaming pass gives instant text; a full-context pass corrects the open sentence at
  every pause.
- **One model, many sessions.** Weights are shared, and each session runs on its own thread. Use the built-in threads or
  plug in your own pool.
- **Built to be embedded.** Hidden symbols, no exceptions across the C API, no setup call, every function safe
  to call with `NULL`.
- **Hostile files expected.** Every size and index in a model is checked. CI loads damaged models under AddressSanitizer
  and UndefinedBehaviorSanitizer, and runs the whole suite under ThreadSanitizer.

## Performance

The C++ port against the original Rust engine, with the same audio and the same speech flags:

| | Rust | tinyasrpp | × real time | Peak memory, Rust → C++ |
|---|---:|---:|---:|---:|
| English, 81 s, 1 thread | 1.30 s | **1.30 s** | 62× | 117 → **102 MB** |
| English, 81 s, 4 threads | 0.61 s | **0.58 s** | 140× | 123 → **104 MB** |
| Japanese, 78 s, 1 thread | 1.56 s | **1.63 s** | 48× | 120 → **119 MB** |
| Japanese, 78 s, 4 threads | 0.63 s | **0.65 s** | 120× | 157 → **136 MB** |
| Live, 31 s, 1 thread | 9.40 s | **9.32 s** | 3.3× | 189 → **166 MB** |

**Accuracy is the original's.** On 362 [FLEURS](https://huggingface.co/datasets/google/fleurs) clips in 17 languages, the
text and every word time were identical to the Rust engine's. Word error rate: 7.7 % in English (96 clips), 6.9 % in
Russian (75 clips). For other languages, see tinyasr's [benchmark](https://dkaraush.github.io/tinyasr/benchmark.html).

<sub>Apple M3 Pro on battery in low power mode; medians of 3 to 5 runs, one run for live audio. 28 to 49 % of this audio is
silence, which is skipped. With all of it marked as speech, the first row takes 2.4 s and 204 MB, and long live sessions
reach 400 MB. The Rust engine ran without its speech detector and with our [end mark fix](docs/end-marks.md).</sub>

## Platforms

| | |
|---|---|
| macOS, ARM64 | tested, and compared with the Rust engine byte for byte |
| macOS, x86-64 | tested under Rosetta |
| Linux, ARM64 and x86-64 | tested in CI |
| Windows, x86-64 | tested in CI |
| Android | ARM64 tested on an Android 13 emulator; 32-bit ARM and x86-64 compile in CI |
| AVX-VNNI and AVX-512 | tested in CI on emulated Intel CPUs |
| iOS | not tried yet |

## Documentation

- **[Guide](docs/guide.md)**: speech flags, live events, vocabulary, paragraphs, threads, building
- **[Models](docs/models.md)**: which file speaks which language, and where to download it
- **[API](include/tinyasrpp.h)**: every function, in one commented header
- **[Contributing](CONTRIBUTING.md)**: source layout, tests, comparing with the Rust engine
- **[Changelog](CHANGELOG.md)**: until 1.0, a minor version (0.2) may change the API; a patch version (0.1.1) will not

## Differences from tinyasr

Ported from commit `c2e03f26` (2026-12-29).

- No built-in Silero speech detector: `push` takes a speech flag, and `finish` takes whether the utterance is complete.
- Sentences in Japanese, Cantonese, Bengali and six other languages no longer end in two marks, such as `。.`:
  [the problem and the fix](docs/end-marks.md).
- Words have a `confidence`, and phrases to favour can be set from C.
- Functions start with `tinyasrpp_`, because their arguments differ from upstream's.
- Left out: WebAssembly, SIMD for 32-bit ARM and for x86 without AVX2 (plain C++ runs there), model formats before TZF3.

## Licence and credits

Apache License 2.0, like tinyasr: see [LICENSE](LICENSE). The engine design and the models are the work of
[dkaraush](https://github.com/dkaraush/tinyasr) and contributors; this project ports them to C++.

- **Models** are not in this repository. They belong to tinyasr and have the same licence. Its authors trained them mainly
  on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0), and the Uzbek model together with
  [kotib.ai](https://kotib.ai/).
- **Built in:** the decompressor of [miniz](https://github.com/richgel999/miniz) (MIT, [its licence](third_party/miniz/LICENSE)),
  for the compressed model files.
- **Test clips** in `tests/golden` are from [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC BY 4.0),
  unchanged.
