#!/usr/bin/env python3
"""Runs the same audio through upstream's Rust library and this one and compares the JSON byte for byte.

  tools/parity.py BUILD_DIR [--arch x86_64|arm64] [--stream] [--clips N] [--only LANG,...] [--long] [--env K=V ...]
                  [--args "--phrases a|b"] [--all-models]

Needs tools/fetch_test_data.sh and the Rust build of examples/transcribe.cpp as .ref/oracle-<arch>. Speech flags are
Silero's own, saved once. The Rust output is kept in .ref/cache: it changes only with the command and that program.
Only "confidence", which upstream does not have, is left out of the comparison."""
import argparse, glob, hashlib, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

SETS = [("en_us", "en-ru-uk", "en"), ("ru_ru", "en-ru-uk", "ru"), ("cmn_hans_cn", "zh", "zh-Hans"), ("ar_eg", "ar", "ar-EG"), ("km_kh", "en-km", "km"),
        ("ko_kr", "ko", "ko"), ("ja_jp", "ja", "ja"), ("nl_nl", "nl-sv-no-da-is-af", "nl")]
ZIPFORMER = {"en-ru-uk", "zh", "ar", "en-km"}
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = ".ref"
os.environ["TINYASR_SILERO"] = f"{REF}/models/silero_vad.onnx"

p = argparse.ArgumentParser()
p.add_argument("build"); p.add_argument("--arch", default="arm64"); p.add_argument("--stream", action="store_true")
p.add_argument("--clips", type=int, default=4); p.add_argument("--only", default=""); p.add_argument("--long", action="store_true")
p.add_argument("--all-models", action="store_true", help="every downloaded model in its first language, on one English clip")
p.add_argument("--zipformer", action="store_true", help="only the Zipformer2 models"); p.add_argument("--jobs", type=int, default=6)
p.add_argument("--env", action="append", default=[]); p.add_argument("--args", default=""); p.add_argument("--voiced", action="store_true", help="every frame is speech, no Silero runs")
a = p.parse_args()
env = {**os.environ, **dict(e.split("=", 1) for e in a.env)}
oracle, ours = f"{REF}/oracle-{a.arch}", f"{a.build}/transcribe"
stamp = hashlib.sha1(open(oracle, "rb").read()).hexdigest()
os.makedirs(f"{REF}/cache", exist_ok=True)


def run(exe, args, env):
    r = subprocess.run([exe, *args], capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(f"{exe}: exit {r.returncode} {r.stderr.strip()[-300:]}")
    return r.stdout


def cached(args):
    key = hashlib.sha1(repr((stamp, args, a.env)).encode()).hexdigest()
    path = f"{REF}/cache/{key}"
    if not os.path.exists(path):
        out = run(oracle, args, env)
        open(path + ".tmp", "w").write(out); os.replace(path + ".tmp", path)
    return open(path).read()


def flags(wav):
    """Silero's flags of one recording, as <dir>/0.flags."""
    d = f"{REF}/cache/flags-" + hashlib.sha1(wav.encode()).hexdigest()
    if not os.path.exists(f"{d}/0.flags"):
        t = f"{d}.tmp{os.getpid()}"
        shutil.rmtree(t, ignore_errors=True); os.makedirs(t)
        model, lang = next((m, l) for c, m, l in SETS if c in wav)
        run(f"{REF}/oracle-arm64", ["--model", f"{REF}/models/{model}.tzf", "--lang", lang, "--beam", "1", wav], {**os.environ, "ORACLE_SILERO": "1", "ORACLE_FLAGS_OUT": t})
        shutil.rmtree(d, ignore_errors=True); os.replace(t, d)
    return d


def job(j):
    clip_dir, model, lang, wav, open_end = j
    args = ["--model", f"{REF}/models/{model}.tzf", "--lang", lang] + (["--open"] if open_end else []) + a.args.split()
    args += ["--stream", "--fixed-clock"] if a.stream else []
    args += [] if a.voiced else ["--flags", flags(wav)]
    want, t0 = cached(args + [wav]), time.time()
    try:
        got = run(ours, args + [wav], env)
    except RuntimeError as e:
        return j, False, str(e), 0
    got = re.sub(r',"confidence":[0-9.]+', "", got)
    if got == want:
        return j, True, len(want), time.time() - t0
    i = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
    return j, False, f"at {i}:\n    want ...{want[max(0, i - 60):i + 100]!r}\n    got  ...{got[max(0, i - 60):i + 100]!r}", 0


jobs = []
for d, m, l in SETS:
    if (a.only and l not in a.only.split(",") and d not in a.only.split(",")) or (a.zipformer and m not in ZIPFORMER):
        continue
    wavs = sorted(glob.glob(f"{REF}/clips/{d}/*.wav"))[: a.clips] + ([f"{REF}/work/long-{d}.wav"] if a.long else [])
    jobs += [(d, m, l, w, i % 2 == 0) for i, w in enumerate(wavs)]
if a.all_models:
    wav, jobs = sorted(glob.glob(f"{REF}/clips/en_us/*.wav"))[0], []
    for m in sorted(glob.glob(f"{REF}/models/*.tzf")):
        code = re.search(rb"\x06\x00lang\.0(..)", open(m, "rb").read(1 << 16), re.S) # key, length, value
        n = int.from_bytes(code[1], "little")
        jobs.append(("en_us", os.path.basename(m)[:-4], code.string[code.end():code.end() + n].decode(), wav, False))
t0, bad, size = time.time(), 0, 0
with ThreadPoolExecutor(a.jobs) as ex:
    for j, ok, info, s in ex.map(job, jobs):
        if ok:
            size += info
        else:
            bad += 1
            print("DIFFERENT", j[0], j[1], os.path.basename(j[3]), info)
print(f"{len(jobs) - bad} of {len(jobs)} identical ({size} bytes of JSON), {time.time() - t0:.0f} s")
sys.exit(bad != 0)
