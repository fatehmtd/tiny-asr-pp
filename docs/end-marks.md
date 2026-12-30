# End marks: the problem and the fix

tinyasrpp gives the same results as [tinyasr](https://github.com/dkaraush/tinyasr), with one deliberate exception: how
sentences end in nine languages.

## The problem

In these languages, a sentence could end in two marks: its own, and a Latin full stop.

| Language | Before | Now |
|---|---|---|
| Japanese `ja` | `必要ありません。.` | `必要ありません。` |
| Cantonese `yue` | `。.` | `。` |
| Bengali `bn`, Assamese `as`, Odia `or`, Punjabi `pa` | `।.` | `।` |
| Amharic `am` | `።.` | `።` |
| Armenian `hy` | `։.` | `։` |
| Burmese `my` | `။.` | `။` |

It happened whenever the library knew that the sentence was over: after `finish` with `complete` = 1, after a long pause,
or when the model judged that the speaker had finished. In our samples, that was 127 of 130 clips.

The same cause had two more effects:

- If the model wrote no mark at all, the sentence got a Latin `.` instead of the language's own full stop.
- In live audio, a sentence did not become final at its end mark, only at a pause.

## The cause

When a sentence is over and has no end mark, the library adds a full stop. To do so, it must know the language's marks.
`.`, `?`, `!`, `…`, `។` and `؟` are built in. A model file can declare others in three settings:

| Setting | Meaning | In the Chinese model |
|---|---|---|
| `lang.K.full_stop` | the mark to add | `。` |
| `lang.K.ends` | marks that end a sentence | `。？！` |
| `lang.K.trim` | marks to drop before adding one | `，、；：` |

The Chinese, Hindi, Marathi, Urdu and Khmer files declare theirs. The files for the nine languages above do not, although
the models do write these marks. So the library read `ありません。` as a sentence without an end, and added a `.`.

It is not a mistake in the port: tinyasr has the same models and gives the same output.

## The fix

When a model file declares neither `full_stop` nor `ends`, the library now fills in the marks of these nine languages:

| Language | Full stop | Ends a sentence | Dropped before a full stop |
|---|---|---|---|
| `ja`, `yue` | `。` | `。` `？` `！` | `，` `、` `；` `：` |
| `as`, `bn`, `or`, `pa` | `।` | `।` | |
| `am` | `።` | `።` `፧` | `፣` `፤` `፥` `፦` |
| `hy` | `։` | `։` | `՝` |
| `my` | `။` | `။` | `၊` |

A closing `」` after an end mark is now also accepted, as `"` and `»` already were: `「はい。」` is a finished sentence.

What a model file declares always comes first. If tinyasr publishes corrected files, they simply take over. Other languages
are not affected.

The code is `own_marks` in [src/text.cpp](../src/text.cpp), called where [src/model.cpp](../src/model.cpp) reads the
languages of a model.

## What it changes for you

- If you removed the extra `.` yourself, you can stop. Doing it still does no harm.
- Live `commit` events can come earlier in these languages, one for each sentence.
- Speech that is cut off can now end in `...` in these languages, as in the others. This is only with `complete` = 0.

## How it was checked

With clips from [FLEURS](https://huggingface.co/datasets/google/fleurs), in all nine languages:

| Check | Before | After |
|---|---|---|
| Recordings that end in two marks | 100 of 103 | 0 of 103 |
| Live audio that ends in two marks | 27 of 27 | 0 of 27 |
| Wrong characters in live audio, 69 clips | 6.32 % | 6.33 % |

- In recordings, nothing but the end marks changed. In live audio, the words changed in 4 of 69 clips, because sentences
  become final at other moments. The total differs by one character in 6380.
- [tools/oracle.patch](../tools/oracle.patch) makes the same change in the Rust library. Both then gave identical output
  for all 121 clips compared.
- `tests/unit.cpp` checks the marks of each language, and the `golden_ja` tests check a whole clip.
