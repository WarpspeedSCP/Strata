#!/usr/bin/env python3
"""Layer-split disk-spill test: a follow-up to conversation A must decode the same tokens whether A's state was
still live (reference: A then the follow-up) or came back from the spill directory (second engine: A, then B - which
parks A, evicts it from the one RAM slot and spills it - then the follow-up).

Greedy; run with --extra "--pcie-frac 0 --adapt-every 1000000" for exactness.

  python3 tools/spill_test.py --exe build-hip/strata --config strata-<model>.json
"""
import argparse, json, os, re, shutil, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_test import Engine, tokenizer  # noqa: E402

DOC = ("The history of the printing press begins with movable type in East Asia and continues with Gutenberg's "
       "press in Mainz around 1450, which spread across Europe within decades, lowered the cost of books, changed "
       "how scholars, merchants and churches shared knowledge, and fed the Reformation and the scientific "
       "revolution. ")

CACHE_FLAGS = {
    "--prompt-cache", "--conversation-cache-mib", "--conversation-cache-slots",
    "--conversation-cache-min-free-mib", "--conversation-cache-min-tokens",
    "--conversation-cache-park-gain", "--conversation-cache-spill-dir",
    "--conversation-cache-disk-mib",
}


def without_cache_flags(args):
    out = []
    i = 0
    while i < len(args):
        if args[i] in CACHE_FLAGS:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def chat(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def gen(eng, out, ids, n):
    eng.send(f"GEN {n} " + ",".join(map(str, ids)))
    got = []
    for line in out:
        if line.startswith("T "):
            got.append(int(line.split()[1]))
        elif line.startswith("DONE") or line.startswith("ERR"):
            return got, line
    raise SystemExit("the engine ended")


def reused_of(done):
    fields = done.split()
    return int(fields[8]) if len(fields) > 8 and fields[8].lstrip("-").isdigit() else 0


def run(exe, cfg, tok, name, extra, spill_dir):
    log_path = Path(tempfile.gettempdir()) / f"spill_test_{name}.log"
    gpus = ",".join(map(str, cfg.get("gpu") or [0]))
    os.environ["BATCH_TEST_LOG"] = str(log_path)
    env = {"STRATA_IQ_MT_MIN": "1", "STRATA_SNAPSHOT_VERIFY": "1", "HIP_VISIBLE_DEVICES": gpus}
    eng = Engine(exe, cfg, 0, env, extra)
    try:
        out = eng.lines()
        pa = tok.encode(chat(DOC * 20 + "\nSummarize this text in five sentences."), parse_special=True)
        pb = tok.encode(chat("Write a short poem about the sea, then explain its metaphors." * 6), parse_special=True)
        ans, _ = gen(eng, out, pa, 16)
        if spill_dir is not None:
            gen(eng, out, pb, 16)
            # One more conversation keeps B parked while C is live: parking C then evicts A from the single RAM
            # slot and spills it.  (A, B, A alone takes A back from RAM before B is parked, so it never spills.)
            pc = tok.encode(chat("Explain the water cycle, evaporation, condensation and precipitation." * 10),
                            parse_special=True)
            gen(eng, out, pc, 16)
        end = tok.encode("<|im_end|>\n", parse_special=True)
        follow = pa + ans + ([] if ans and ans[-1] in end else end) + \
            tok.encode(chat("Now give three keywords for that text, with one sentence each."), parse_special=True)
        t0 = time.time()
        got, done = gen(eng, out, follow, 16)
        dt = time.time() - t0
        eng.send("QUIT")
        eng.p.wait(timeout=300)
    finally:
        eng.log.close()
    log = log_path.read_text(errors="replace")
    return got, done, dt, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--extra", default="--pcie-frac 0 --adapt-every 1000000")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tok = tokenizer(cfg["tokenizer"])
    base = without_cache_flags(list(cfg["args"]))
    extra = a.extra.split()

    spill_dir = Path(tempfile.mkdtemp(prefix="strata-spill-test-"))
    try:
        ref_got, ref_done, _, ref_log = run(
            a.exe, dict(cfg, args=base), tok, "ref",
            extra + ["--conversation-cache-mib", "4096", "--conversation-cache-slots", "4", "--prompt-cache", "6"],
            None)
        disk_got, disk_done, disk_s, disk_log = run(
            a.exe, dict(cfg, args=base), tok, "disk",
            extra + ["--conversation-cache-mib", "4096", "--conversation-cache-slots", "1", "--prompt-cache", "6",
                     "--conversation-cache-spill-dir", str(spill_dir), "--conversation-cache-disk-mib", "16384"],
            spill_dir)
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)

    spilled = re.findall(r"conversation cache disk: spilled \d+ tokens[^\n]*", disk_log)
    restored = re.findall(r"conversation cache disk: (?:streamed|restored) \d+ tokens from disk[^\n]*", disk_log)
    print(f"reference: reused={reused_of(ref_done)}")
    print(f"disk:      reused={reused_of(disk_done)} follow-up {disk_s:.2f} s")
    print("spill lines:", spilled[-1:] or "none")
    print("restore lines:", restored[-1:] or "none")
    print("follow-up tokens:", "IDENTICAL" if ref_got == disk_got else "DIFFER")
    if ref_got != disk_got:
        first = next((k for k in range(min(len(ref_got), len(disk_got))) if ref_got[k] != disk_got[k]), None)
        print(f"  first difference at {first} ({len(ref_got)} / {len(disk_got)})")
    if not spilled or not restored:
        print("missing spill or disk-restore evidence; stderr tails:")
        print("\n".join(disk_log.splitlines()[-20:]))
    return 0 if ref_got == disk_got and reused_of(disk_done) > 0 and spilled and restored else 1


if __name__ == "__main__":
    sys.exit(main())
