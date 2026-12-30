#!/usr/bin/env bash
# Writes tests/golden/<arch>/ with upstream's Rust library (.ref/oracle-<arch>, see tools/parity.py), and the speech flags
# with its Silero VAD. Needed only after moving to another upstream version.
set -euo pipefail
cd "$(dirname "$0")/.."
export TINYASR_SILERO=.ref/models/silero_vad.onnx
export ROSETTA_ADVERTISE_AVX=1   # on a Mac: the AVX2 kernels, whose results the x86-64 files hold
for c in en:en-ru-uk ja:ja; do
    l=${c%%:*} m=.ref/models/${c##*:}.tzf t=$(mktemp -d)
    ORACLE_SILERO=1 ORACLE_FLAGS_OUT=$t .ref/oracle-arm64 --model "$m" --lang "$l" --beam 1 "tests/golden/$l.wav" > /dev/null
    mkdir -p "tests/golden/$l" && cp "$t/0.flags" "tests/golden/$l/0.flags"
    for a in arm64 x86_64; do for mode in file stream; do
        s=(); [ $mode = stream ] && s=(--stream --fixed-clock)
        .ref/oracle-$a --model "$m" --lang "$l" --flags "tests/golden/$l" ${s[@]+"${s[@]}"} "tests/golden/$l.wav" | cut -f 2 > "tests/golden/$a/$l-$mode.json"
    done; done
done
