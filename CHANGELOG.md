# Changelog

Versions follow [semantic versioning](https://semver.org). Until 1.0, a new minor version may change the API.

## 0.1.1 (unreleased)

- Model files load as tinyasr ships them, compressed with gzip. Every function that loads a model accepts them, and their
  checksum is verified. Unpacked files still load faster and need less memory while loading.
- The decompressor is part of [miniz](https://github.com/richgel999/miniz) (MIT license), built into the library under names
  of its own. There is still nothing else to link.

## 0.1.0 (2026-12-30)

The first release: [tinyasr](https://github.com/dkaraush/tinyasr) at commit `c2e03f26`, ported from Rust to C++17 with a C
API.

- Speech recognition for recordings and live audio, with punctuation, word times and confidences. It runs all 38 tinyasr
  models, for 73 languages.
- Language identification, paragraphs, and names and terms to favour.
- Kernels for ARM64 (NEON, `sdot`, `smmla`) and x86-64 (AVX2, AVX-VNNI, AVX-512 VNNI), chosen when it runs. Plain C++
  elsewhere.
- The library's own threads, or your thread pool.
- CMake package, four example programs, and documentation.

Different from tinyasr:

- No built-in speech detector. The program says which audio is speech.
- Sentences in nine languages no longer end in two marks, such as `。.`. See [End marks](docs/end-marks.md).

Known limits:

- AVX-VNNI and AVX-512 are tested on emulated Intel CPUs, Android on an emulator, and iOS not at all. See the table of
  platforms in the [README](README.md).
- Model files must be unpacked before loading.
