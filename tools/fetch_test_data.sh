#!/usr/bin/env bash
# Downloads test models and speech clips into .ref/ (git-ignored). Already present files are kept.
#   tools/fetch_test_data.sh        the test set
#   tools/fetch_test_data.sh --all  every shipped recognizer model too (~1.5 GB)
#   tools/fetch_test_data.sh en-ru-uk.tzf ja.tzf   only these models, no clips: enough for ctest
#   tools/fetch_test_data.sh fr-de.tzf.gz          one as upstream ships it, not unpacked
set -euo pipefail
cd "$(dirname "$0")/.."
commit=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
fleurs=https://huggingface.co/datasets/google/fleurs/resolve/main/data   # CC BY 4.0
mkdir -p .ref/models .ref/clips

model() {
    [ -s ".ref/models/$1" ] && return 0
    local unpack="gzip -dc"; [ "$1" = "${1%.gz}" ] || unpack=cat
    curl -sfL --retry 3 --max-time 280 "https://raw.githubusercontent.com/dkaraush/tinyasr/$commit/models/${1%.gz}.gz" |
        $unpack > ".ref/models/$1.part.$$" && mv ".ref/models/$1.part.$$" ".ref/models/$1"
}
# The first $2 MB of a language's test archive: a cut-off tar, so tar's error at the end is expected.
clips() {
    [ -s ".ref/clips/$1/test.tsv" ] && return 0
    mkdir -p ".ref/clips/$1"
    curl -sfL --retry 3 --max-time 200 -r "0-$(($2 * 1000000))" "$fleurs/$1/audio/test.tar.gz" -o ".ref/clips/$1.tgz"
    { gzip -dc ".ref/clips/$1.tgz" 2>/dev/null || true; } | tar -xf - -C ".ref/clips/$1" --strip-components 1 2>/dev/null || true
    rm ".ref/clips/$1.tgz"
    local last; last=$(ls -t ".ref/clips/$1"/*.wav | head -1); rm "$last"   # the one that was cut off
    curl -sfL --retry 3 --max-time 60 "$fleurs/$1/test.tsv" -o ".ref/clips/$1/test.tsv"
}
export -f model clips; export commit fleurs

models="en-ru-uk.tzf en-km.tzf zh.tzf ar.tzf ko.tzf ja.tzf nl-sv-no-da-is-af.tzf silero_vad.onnx tinylid.bin tinypar.tpar"
if [ $# -gt 0 ] && [ "$1" != --all ]; then
    for m in "$@"; do model "$m"; done
    exit
fi
[ "${1:-}" = --all ] && models="$models am.tzf be.tzf bg-sr-hr-bs-sl-mk.tzf bn.tzf el.tzf en-es-it-pt.tzf en-fa.tzf fa.tzf fr-de.tzf \
gu-bn-pa-si-or-as.tzf he.tzf hi-mr-ur.tzf hu-fi-et.tzf id-ms.tzf ka-hy.tzf kk-ky.tzf ku.tzf lt-lv.tzf mn.tzf my.tzf pl-cs-sk.tzf \
ro-sq.tzf ta-te-kn-ml.tzf tg.tzf th-lo.tzf tk.tzf tr-az.tzf tt-ba.tzf uz.tzf vi.tzf yue.tzf"
echo $models | tr ' ' '\n' | xargs -P 5 -n 1 bash -c 'model "$1" || echo "FAILED $1" >&2' _
printf '%s\n' en_us:42 ru_ru:42 uk_ua:8 km_kh:8 cmn_hans_cn:8 ar_eg:8 ko_kr:8 ja_jp:8 nl_nl:8 |
    xargs -P 4 -n 1 bash -c 'clips "${1%%:*}" "${1##*:}" || echo "FAILED $1" >&2' _
