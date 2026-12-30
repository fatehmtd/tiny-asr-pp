# Guide

The [header](../include/tinyasrpp.h) describes every function. This page explains how they fit together. The
[examples](../examples) are short programs to copy from.

- [Audio](#audio)
- [Which audio is speech](#which-audio-is-speech)
- [Recordings](#recordings)
- [Live audio](#live-audio)
- [Turning words into text](#turning-words-into-text)
- [Names and terms](#names-and-terms)
- [Paragraphs](#paragraphs)
- [Finding the language](#finding-the-language)
- [Threads](#threads)
- [Errors and lifetimes](#errors-and-lifetimes)
- [Building](#building)

## Audio

Mono 32-bit float samples at 16 kHz, from -1 to 1. Convert 16-bit samples by dividing by 32768. The library does not
resample, except in `tinyasrpp_lid_predict`. Push any number of samples at a time.

## Which audio is speech

The library does not detect speech. Every push says whether its audio is speech (`voiced`), and `finish` says whether the
speaker is done (`complete`).

| Your audio | `voiced` | `complete` |
|---|---|---|
| Your detector cuts it into utterances: one session or file for each | 1 in every push | 1 |
| Continuous: push all of it, silence too | what your detector says about this chunk | 0 if it may stop mid-sentence, else 1 |

**Audio marked as silence is not recognized.** If a detector misses quiet speech, those words are missing or wrong. When
in doubt, say speech. The cost is some extra work and less exact word times.

The library works in frames of 40 ms. A frame is speech if any push that touches it says so.

With continuous audio, the flags also show where the pauses are, and the library uses them to end sentences. If you push
everything as speech, it still recognizes it, but it finds sentence ends less well in live audio.

Set your detector to suit the model. `tinyasrpp_vad_thresholds` returns the Silero VAD probabilities the model was tuned
with: 0.5 to start and 0.35 to stop for most, but 0.10 and 0.06 for Arabic.

With `complete` = 1, the last sentence gets the language's full stop, unless the model already wrote an end mark. With 0, the model
judges from the sound, and speech that was cut off ends in `...`.

## Recordings

```c
tinyasrpp_file *file = tinyasrpp_file_new(models, "en", 0, err, sizeof err);
while (read_some(samples, &count)) {
    tinyasrpp_file_push(file, samples, count, 1);
    while ((words = tinyasrpp_file_next(file))) use(words);
}
tinyasrpp_file_finish(file, 1);
while ((words = tinyasrpp_file_next(file))) use(words);
```

Call `next` as you push. Each call recognizes one piece, and the audio it no longer needs is freed. `NULL` means it needs
more audio or, after `finish`, that there is no more.

The third argument of `tinyasrpp_file_new` is the beam width: how many alternatives are kept while decoding. 0 means the
default, 4. The fastest is 1.

`tinyasrpp_file_progress` and `tinyasrpp_file_position` tell how far it is.

## Live audio

```c
tinyasrpp_session *session = tinyasrpp_session_new(models, "en", NULL, 0, 0, err, sizeof err);
const char *events = tinyasrpp_session_push(session, samples, count, voiced);   /* for every chunk */
events = tinyasrpp_session_finish(session, 1);
```

Both calls return a JSON array of events, often an empty one:

| Event | Meaning | What to do |
|---|---|---|
| `{"type":"partial","open":[…],"tail":[…]}` | the sentence being spoken, as heard so far | show `open` then `tail`, in place of the last partial |
| `{"type":"commit","words":[…]}` | final words | append them to the transcript |
| `{"type":"eou","at":3.10,"p":0.930}` | a pause at 3.10 s, and how likely it is that the speaker has finished | use it to decide when to answer, if you need to |
| `{"type":"replace","words":[…]}` | only at the end, and only with a [paragraph model](#paragraphs) | replace the whole transcript |

Partials change as more is heard. This is [live.cpp](../examples/live.cpp) on a 4 s clip, shortened:

```
  0.70  so far   The scenes are still
  1.30  so far   The scenes are displayed on the bottom.
  2.00  so far   The scenes are displayed on the pyramids.
  3.60  so far   The scenes are displayed on the pyramids, and the different pyramids are lit up.
  4.32  finished 0.519
  4.32  final    The scenes are displayed on the pyramids, and the different pyramids are lit up.
```

A push usually returns at once, but now and then it recognizes the open sentence again. Do not call it on the thread that
delivers the audio: put the audio in a queue and push from a thread of your own.

On an Apple M3 Pro in low power mode, live audio takes 30 to 50 % of one core. On a slow device, pass a non-zero
`low_cpu` to recognize again less often, which about halves that. The library times itself with the system's clock and
adapts, so live results can differ from run to run. Pass your own `clock` if you need them to repeat.

To start over or drop what was said, free the session and make a new one. That is cheap, because the model stays loaded.

## Turning words into text

Put a space before each word, except the first and those with `"join":true`. Chinese, Korean and Khmer are written with
such words.

`start` and `end` are in seconds from the start of the audio. `confidence` goes from 0 to 1. It is useful for comparing
words, but it is not a measured probability of being right.

Use a JSON parser. The `text_of` function in the examples only understands what this library writes.

## Names and terms

The recognizer can favour words it would otherwise get wrong:

```c
const char *names[] = {"Sintra", "Lord Byron"};
tinyasrpp_file_set_phrases(file, names, 2, 0);                                 /* 0: the default strength */
tinyasrpp_file_set_context(file, "A trip to Sintra, Portugal", NULL, NULL, 0); /* or: rare words from a title */
```

In one of the test clips, this changes "town of Centra" to "town of Sintra". The same functions exist for sessions. The
last call counts, whichever of the two it is.

The score is added for every token of a phrase; the default is 1.3. A higher one finds the phrases more often, also where
nobody said them. The first 64 phrases count. Very short ones (a single token) and very long ones (more than 12 tokens)
have no effect, and neither has any phrase with a beam width of 1.

## Paragraphs

Load `tinypar.tpar` with `tinyasrpp_set_para_file` before you start a session or file. Longer texts (300 characters and
more) then contain words that are `"\n"` (new line) or `"\n\n"` (new paragraph). Do not add spaces around them.

A file returns them as it goes. A session returns them at the end, in one `replace` event with the whole text.

## Finding the language

A session or file recognizes one language. If you do not know which, ask first:

```c
char lang[32];
float p;
if (tinyasrpp_lid_detect(lid, samples, count, "en,ru,uk", lang, sizeof lang, &p) == 1)
    session = tinyasrpp_session_new(models, lang, NULL, 0, 0, err, sizeof err);
```

`lid` comes from `tinyasrpp_lid_load` and the 4 MB file `tinylid.bin`. Pass only speech, because music and silence mislead
it. It uses the first 30 s. Give it the languages you expect: the fewer there are, the more often it is right.
[language.cpp](../examples/language.cpp) asks for all languages of a model.

## Threads

By default, every call does its work on the thread that makes it. To speed up a single recognition:

- `tinyasrpp_set_threads(models, 4)` starts three more threads that belong to the model, or
- `tinyasrpp_set_parallel_for` uses your own thread pool.

Set this while no session or file is running. The number of threads does not change the results.

One loaded model can serve many sessions and files at once, each on its own thread. A single session, file or language
model must not be used from two threads at the same time.

## Errors and lifetimes

- Functions that load or create something return `NULL` on failure and write the reason to `err`.
- Model files are checked while loading, so a damaged one is refused. They may be compressed (`.gz`) or
  [unpacked](models.md#download).
- C++ exceptions never leave the library.
- Every function accepts `NULL` for its object and then does nothing.
- Returned strings belong to the object. They are valid until the next call on it, so copy what you want to keep.
- Free the models last, after all their sessions and files.

## Building

You need CMake 3.16 and a C++17 compiler.

| Option | Default | |
|---|---|---|
| `TINYASRPP_TOOLS` | on, if this is the top project | the examples |
| `TINYASRPP_TESTS` | on, if this is the top project | the tests |
| `TINYASRPP_INSTALL` | on, if this is the top project | rules for `cmake --install` |
| `BUILD_SHARED_LIBS` | off | a shared library, which exports only the functions in the header |

Build in Release mode, because a Debug build is many times slower. That is the default if this is the top project.

You need no flags for newer CPUs. Each set of kernels is compiled with its own, and the library picks one when it runs.

For Android:

```sh
cmake -B build-android -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
      -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=24 -DTINYASRPP_TESTS=OFF
cmake --build build-android
```

Results can differ slightly between systems and processors, usually a word time by one frame (0.04 s). Their maths
libraries round `sin` and `cos` differently, and so do the kernels for ARM and x86.
