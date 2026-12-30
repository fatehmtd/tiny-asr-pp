# Contributing

Bug reports and pull requests are welcome. For a wrong transcript, say which model, language and options you used, and
attach the audio if you may share it. If the Rust library gives the same text, report it to
[tinyasr](https://github.com/dkaraush/tinyasr) instead: this port follows it.

## Tests

```sh
cmake -B build && cmake --build build
tools/fetch_test_data.sh en-ru-uk.tzf ja.tzf tinylid.bin en-ru-uk.tzf.gz tinylid.bin.gz   # without them, the tests that need a model are skipped
ctest --test-dir build --output-on-failure
```

| Test | Checks |
|---|---|
| `unit`, `unit_*` | text rules, gzip, threads, and that all kernels give the results they should. The variants force one kernel each |
| `api` | every function of the header from C, also with `NULL` |
| `example_*` | the example programs |
| `golden_*` | two clips against what the Rust library said (`tests/golden`) |

`build/test_corrupt MODEL [COUNT]` loads damaged copies of a model. Run it with `-fsanitize=address,undefined` after you
change how files are read.

These variables force a slower set of kernels than the CPU's best, to test it:

| Processor | Variable |
|---|---|
| ARM64 | `TINYASR_KERNEL=f32`, `scalar`, `neon`, `dot` or `i8mm` |
| x86-64 | `TINYASR_X86=sse2` or `avx2`; `TINYASR_INT_X86=avx2` or `avxvnni` |

On a Mac with Apple silicon, build with `-DCMAKE_OSX_ARCHITECTURES=x86_64` and set `ROSETTA_ADVERTISE_AVX=1` to run the
AVX2 kernels.

## Where things are

File names follow tinyasr's modules, so that its changes are easy to carry over.

| In `src/` | |
|---|---|
| `capi.cpp` | the C API and the JSON |
| `session.cpp`, `file.cpp` | live audio and recordings: when to decode what |
| `text.cpp`, `unicode.cpp` | from tokens to words, punctuation, word times |
| `model.cpp`, `zipformer.cpp`, `zapformer.cpp` | the network and the search. A model file uses one of the two encoders |
| `fbank.cpp`, `embed.cpp` | audio features and the layers before the encoder |
| `context.cpp`, `tinypar.cpp`, `lid.cpp` | favoured phrases, paragraphs, language identification |
| `tensors.cpp`, `models.cpp` | reading and checking model files |
| `gzip.cpp` | unpacking them, with [miniz](https://github.com/richgel999/miniz)'s decompressor (`third_party/miniz`) |
| `kernels*.cpp`, `kernels_x86.inl`, `loops.inl` | matrix products and other loops, for each kind of CPU |
| `par.cpp` | threads |

## Rules

- **Same results as tinyasr.** A change that alters a transcript needs a reason, a page like
  [docs/end-marks.md](docs/end-marks.md), the same change in `tools/oracle.patch`, and new golden files.
- Multiplications and additions are never fused behind our back (`-ffp-contract=off`), or results drift.
- Files that are compiled for newer CPUs use no templates from the standard library. The linker could otherwise pick their
  copy for the whole program, and it would crash on older CPUs.
- Check every size and index that comes from a model file. No exception may cross the C API.
- `shortcut:` in a comment marks a known limit and when to do better.

## Comparing with the Rust library

`tools/parity.py` runs the same audio through both and compares the JSON byte for byte. It needs Rust 1.85 or later. On an
Apple silicon Mac:

```sh
tools/fetch_test_data.sh                          # models, speech clips and Silero VAD
git clone https://github.com/dkaraush/tinyasr .ref/tinyasr
git -C .ref/tinyasr checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84
git -C .ref/tinyasr apply "$PWD/tools/oracle.patch"   # adds speech flags from outside, corrects the end marks

(cd .ref/tinyasr && cargo build --release --features c-api --target-dir ../target)
c++ -std=c++17 -O2 -DTINYASR_ORACLE examples/transcribe.cpp .ref/target/release/libtinyasr.a -o .ref/oracle-arm64

tools/parity.py build                             # recordings
tools/parity.py build --stream                    # live audio
```

For x86-64, add `--target x86_64-apple-darwin` to `cargo`, `-arch x86_64` to `c++`, take the library from
`.ref/target/x86_64-apple-darwin/release`, name the program `.ref/oracle-x86_64`, and pass `--arch x86_64` to `parity.py`.

Run it after every change to the recognizer. `ctest` alone allows small differences in word times, because systems round
differently.

## Releasing

1. Set the version in `CMakeLists.txt` and in the `FetchContent` example of the README, and describe the changes in
   `CHANGELOG.md`.
2. Push, and wait until CI passes. Update the table of platforms in the README if it tells something new.
3. Tag that commit and publish it: `gh release create v0.1.0 --title 0.1.0 --notes-file NOTES.md`, where the notes are the
   version's part of the changelog.

## Moving to a newer tinyasr

1. Read what changed in its `src` since the commit above, and port it file by file.
2. Update the commit in `tools/fetch_test_data.sh`, in this file, in `docs/models.md` and in the README. Update
   `tools/oracle.patch` if it no longer applies.
3. Build the Rust library again and run `tools/parity.py`, also with `--all-models`.
4. If `tools/gen_unicode.rs` needs a newer Rust, write the tables again. Its first lines say how.
5. Run `tools/update_golden.sh`, which needs both Rust programs, and then `ctest`.
