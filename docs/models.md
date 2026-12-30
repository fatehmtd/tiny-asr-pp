# Models

The models are tinyasr's, in its
[models](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models) directory. They are
licensed under Apache 2.0 like its code. Its [benchmark](https://dkaraush.github.io/tinyasr/benchmark.html) has word error
rates for each language.

## Download

They are compressed there. This library reads them unpacked:

```sh
base=https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models
curl -fL $base/en-ru-uk.tzf.gz | gunzip > en-ru-uk.tzf
```

`tools/fetch_test_data.sh en-ru-uk.tzf` does the same, into `.ref/models`.

A recognizer is a download of about 30 to 40 MB, and 35 to 50 MB unpacked. Two more files are optional:

| File | Size | For |
|---|---|---|
| `tinylid.bin` | 4.4 MB | [finding the language](guide.md#finding-the-language) |
| `tinypar.tpar` | 0.8 MB | [paragraphs](guide.md#paragraphs), in all languages |

`silero_vad.onnx`, also there, is not used by this library.

## Languages

Pass one of these codes as the language. A plain code also works where a model has only variants of it: `uz` means the
first one, `uz-Latn`.

| File | Languages |
|---|---|
| `am.tzf` | Amharic `am` |
| `ar.tzf` | Arabic `ar`, and by region: `ar-EG` `ar-Levantine` `ar-Gulf` `ar-IQ` `ar-MA` `ar-DZ` `ar-TN` `ar-LY` `ar-SD` `ar-YE` `ar-MR` |
| `be.tzf` | Belarusian `be` |
| `bg-sr-hr-bs-sl-mk.tzf` | Bulgarian `bg`, Serbian `sr` (Cyrillic) `sr_latn` (Latin), Croatian `hr`, Bosnian `bs`, Slovenian `sl`, Macedonian `mk` |
| `bn.tzf` | Bengali `bn` |
| `el.tzf` | Greek `el` |
| `en-es-it-pt.tzf` | English `en`, Spanish `es`, Italian `it`, Portuguese `pt` |
| `en-fa.tzf` | English `en`, Persian `fa` |
| `en-km.tzf` | English `en`, Khmer `km` |
| `en-ru-uk.tzf` | English `en`, Russian `ru`, Ukrainian `uk` |
| `fa.tzf` | Persian `fa` |
| `fr-de.tzf` | French `fr`, German `de` |
| `gu-bn-pa-si-or-as.tzf` | Gujarati `gu`, Bengali `bn`, Punjabi `pa`, Sinhala `si`, Odia `or`, Assamese `as` |
| `he.tzf` | Hebrew `he` |
| `hi-mr-ur.tzf` | Hindi `hi` `hi-Deva`, Marathi `mr` `mr-Deva`, Urdu `ur` |
| `hu-fi-et.tzf` | Hungarian `hu`, Finnish `fi`, Estonian `et` |
| `id-ms.tzf` | Indonesian `id`, Malay `ms` |
| `ja.tzf` | Japanese `ja`, in Hiragana `ja-Hira`, in Katakana `ja-Kana` |
| `ka-hy.tzf` | Georgian `ka`, Armenian `hy` |
| `kk-ky.tzf` | Kazakh `kk`, Kyrgyz `ky` |
| `ko.tzf` | Korean `ko` |
| `ku.tzf` | Kurdish: `ku-Kurmanji` `ku-Sorani` |
| `lt-lv.tzf` | Lithuanian `lt`, Latvian `lv` |
| `mn.tzf` | Mongolian `mn` |
| `my.tzf` | Burmese `my` |
| `nl-sv-no-da-is-af.tzf` | Dutch `nl`, Swedish `sv`, Norwegian `no-Bokmål` `no-Nynorsk`, Danish `da`, Icelandic `is`, Afrikaans `af` |
| `pl-cs-sk.tzf` | Polish `pl`, Czech `cs`, Slovak `sk` |
| `ro-sq.tzf` | Romanian `ro`, Albanian `sq` |
| `ta-te-kn-ml.tzf` | Tamil `ta`, Telugu `te`, Kannada `kn`, Malayalam `ml` |
| `tg.tzf` | Tajik `tg` |
| `th-lo.tzf` | Thai `th`, Lao `lo` |
| `tk.tzf` | Turkmen `tk` |
| `tr-az.tzf` | Turkish `tr`, Azerbaijani `az` |
| `tt-ba.tzf` | Tatar `tt`, Bashkir `ba` |
| `uz.tzf` | Uzbek `uz-Latn` (Latin), `uz-Latin-Russian` (mixed), `uz-Cyrl` (Cyrillic), English `en` |
| `vi.tzf` | Vietnamese `vi` |
| `yue.tzf` | Cantonese `yue` |
| `zh.tzf` | Chinese, simplified `zh-Hans` and traditional `zh-Hant` |

From code, use `tinyasrpp_lang_count` and `tinyasrpp_lang`.

## Good to know

- **Arabic needs a sensitive speech detector**: Silero thresholds of 0.10 and 0.06 instead of 0.5 and 0.35. Read them
  with `tinyasrpp_vad_thresholds`.
- **End marks differ from tinyasr in nine languages**: `am`, `as`, `bn`, `hy`, `ja`, `my`, `or`, `pa` and `yue`. tinyasr can
  end a sentence twice there, as in `ありません。.`; this library does not. See [End marks](end-marks.md).
