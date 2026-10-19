#!/usr/bin/env python3
"""Old/new conversation-switch benchmark for long agent contexts.

Three arms:
  old-default: origin/main, conversation cache off
  old-ram:     origin/main, RAM cache only (1 slot, 14 GiB)
  new-disk:    this branch, same RAM cache plus the staged disk spill

Each conversation is read once, then revisited twice.  Revisits extend the previous prompt with the generated
answer and a short user turn, so the parked live state is a prefix of the next request.  All arms use the same
token ids.  Outputs are compared token-for-token.

  python3 tools/switch_bench.py --config strata-unsloth-ud-iq4_xs.json \
      --old /tmp/strata-baseline/build-hip/strata --new build-hip/strata
"""
import argparse, json, os, re, shutil, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_test import Engine, tokenizer  # noqa: E402

PARA = ("The committee reviewed the long agenda, the budget, the schedule and the open risks, and asked the staff "
        "to report back next quarter with a written plan. ")
SYS_TEXT = ("You are a coding agent working in a large repository. Read the files, run the tests, keep the change "
            "small, and report exactly what you changed. ") * 100
SYSTEM = "<|im_start|>system\n" + SYS_TEXT + "<|im_end|>\n"

CACHE_FLAGS = {
    "--prompt-cache", "--conversation-cache-mib", "--conversation-cache-slots",
    "--conversation-cache-min-free-mib", "--conversation-cache-min-tokens",
    "--conversation-cache-park-gain", "--conversation-cache-spill-dir",
    "--conversation-cache-disk-mib",
}


def without_cache_flags(args):
    out, i = [], 0
    while i < len(args):
        if args[i] in CACHE_FLAGS:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def user_turn(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def build_prompt(tok, target, tag):
    n = 1
    while True:
        text = SYSTEM + user_turn(tag + ". " + PARA * n)
        ids = tok.encode(text, parse_special=True)
        if len(ids) >= target or n > 100000:
            return ids
        n = max(n + 1, int(n * target / max(1, len(ids))))


def gen(eng, out, ids, max_new):
    eng.send(f"GEN {max_new} " + ",".join(map(str, ids)))
    got = []
    for line in out:
        if line.startswith("T "):
            got.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            f = line.split()
            return got, {
                "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]),
                "reused": int(f[8]), "finish": f[5], "done": line,
            }
        elif line.startswith("ERR"):
            raise SystemExit(f"engine error: {line}")
    raise SystemExit("engine ended")


def mem_available_kb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return 0


def vmhwm_kb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def dir_bytes(path):
    total = 0
    if path and path.exists():
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    return total


def run_arm(name, exe, cfg, args, tok, prompts, max_new, spill_dir):
    log_path = Path(tempfile.gettempdir()) / f"switch_bench_{name}.log"
    os.environ["BATCH_TEST_LOG"] = str(log_path)
    gpus = ",".join(map(str, cfg.get("gpu") or [0]))
    env = {"STRATA_IQ_MT_MIN": "1", "HIP_VISIBLE_DEVICES": gpus}
    if spill_dir is not None:
        shutil.rmtree(spill_dir, ignore_errors=True)
        spill_dir.mkdir(parents=True)
    before_kb = mem_available_kb()
    eng = Engine(exe, dict(cfg, args=args), 0, env, [])
    out = eng.lines()
    rows = []
    outputs = []
    try:
        # warmup, not recorded
        gen(eng, out, tok.encode("<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n", parse_special=True), 2)
        for phase in (0, 1, 2):
            for i, prompt in enumerate(prompts):
                t0 = time.time()
                answer, done = gen(eng, out, prompt, max_new)
                rows.append({"arm": name, "phase": phase, "conv": i, "wall_s": time.time() - t0,
                             "out_len": len(answer), **done})
                outputs.append(answer)
                if phase < 2:
                    end = tok.encode("<|im_end|>\n", parse_special=True)
                    q = ("Give three keywords for the text above, with one sentence each."
                         if phase == 0 else "Now list the two main risks, briefly.")
                    prompts[i] = prompt + answer + ([] if answer and answer[-1] in end else end) + \
                        tok.encode(user_turn(q), parse_special=True)
                print(f"{name} phase {phase} conv {i}: {done['prompt_tokens']} toks, reused {done['reused']}, "
                      f"prompt {done['prompt_ms']/1000:.2f}s, wall {rows[-1]['wall_s']:.2f}s", flush=True)
                if phase == 0 and i == 1 and name in ("old-ram", "old-ram4", "new-ram4", "new-ram6", "new-ram8", "new-disk", "new-disk6", "new-disk8"):
                    log = log_path.read_text(errors="replace") if log_path.exists() else ""
                    if "parked" not in log or "skip parking (snapshot" in log:
                        raise SystemExit(f"{name}: parking gate failed; tail:\n" + "\n".join(log.splitlines()[-20:]))
        hwm = vmhwm_kb(eng.p.pid)
        eng.send("QUIT")
        eng.p.wait(timeout=600)
    finally:
        eng.log.close()
    log = log_path.read_text(errors="replace")
    return {
        "arm": name, "exe": exe, "rows": rows, "outputs": outputs, "log": log,
        "log_path": str(log_path), "vmhwm_kb": hwm, "mem_available_before_kb": before_kb,
        "mem_available_after_kb": mem_available_kb(), "disk_bytes": dir_bytes(spill_dir),
        "spills": len(re.findall(r"conversation cache disk: spilled ", log)),
        "disk_restores": len(re.findall(r"conversation cache disk: (?:streamed|restored) .* from disk", log)),
        "ram_parked": len(re.findall(r"conversation cache: parked ", log)),
        "ram_restores": len(re.findall(r"conversation cache: restored ", log)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--old", required=True, help="origin/main engine")
    ap.add_argument("--new", required=True, help="branch engine")
    ap.add_argument("--targets", default="105000,110000,115000")
    ap.add_argument("--prompts-json", default="", help="labels + ready token-id prompts from omp_history_prompts.py")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--arms", default="old-default,old-ram,new-disk")
    ap.add_argument("--out", default="/tmp/strata_switch_bench.json")
    ap.add_argument("--exact", action="store_true", help="add --pcie-frac 0 for token-identical runs")
    ap.add_argument("--extra", default="", help="extra engine arguments for every arm")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    tok = tokenizer(cfg["tokenizer"])
    base = without_cache_flags(list(cfg["args"]))
    if a.prompts_json:
        source = json.loads(Path(a.prompts_json).read_text())
        prompts = source["prompts"]
        targets = [len(p) for p in prompts]
        print("real prompts:", list(zip(source.get("labels", []), targets)), flush=True)
    else:
        targets = [int(x) for x in a.targets.split(",")]
        tags = ["Benchmark conversation Alpha, topic distributed systems",
                "Benchmark conversation Beta, topic compiler internals",
                "Benchmark conversation Gamma, topic datastore repair"]
        prompts = [build_prompt(tok, t, tag) for t, tag in zip(targets, tags)]
        print("target/actual tokens:", [(t, len(p)) for t, p in zip(targets, prompts)], flush=True)

    common = ["--prompt-cache", "6", "--conversation-cache-min-tokens", "2048",
              "--conversation-cache-min-free-mib", "1024", "--adapt-every", "1000000"]
    if a.exact:
        common += ["--pcie-frac", "0"]
    if a.extra:
        common += a.extra.split()
    ram = ["--conversation-cache-mib", "15360", "--conversation-cache-slots", "1"]
    ram4 = ["--conversation-cache-mib", "15360", "--conversation-cache-slots", "4"]
    ram6 = ["--conversation-cache-mib", "6144", "--conversation-cache-slots", "1"]
    ram8 = ["--conversation-cache-mib", "8192", "--conversation-cache-slots", "1"]
    spill_root = Path(tempfile.mkdtemp(prefix="strata-switch-bench-"))
    results = []
    try:
        for name in a.arms.split(","):
            if name == "old-default":
                results.append(run_arm(name, a.old, cfg, base + common, tok, list(prompts), a.max_new, None))
            elif name == "new-default":
                results.append(run_arm(name, a.new, cfg, base + common, tok, list(prompts), a.max_new, None))
            elif name == "old-ram":
                results.append(run_arm(name, a.old, cfg, base + common + ram, tok, list(prompts), a.max_new, None))
            elif name == "old-ram4":
                results.append(run_arm(name, a.old, cfg, base + common + ram4, tok, list(prompts), a.max_new, None))
            elif name == "new-ram4":
                results.append(run_arm(name, a.new, cfg, base + common + ram4, tok, list(prompts), a.max_new, None))
            elif name == "new-ram6":
                results.append(run_arm(name, a.new, cfg, base + common + ram6, tok, list(prompts), a.max_new, None))
            elif name == "new-ram8":
                results.append(run_arm(name, a.new, cfg, base + common + ram8, tok, list(prompts), a.max_new, None))
            elif name == "new-disk8":
                spill = spill_root / name
                results.append(run_arm(name, a.new, cfg, base + common + ram8 +
                                       ["--conversation-cache-spill-dir", str(spill),
                                        "--conversation-cache-disk-mib", "98304"],
                                       tok, list(prompts), a.max_new, spill))
            elif name == "new-disk6":
                spill = spill_root / name
                results.append(run_arm(name, a.new, cfg, base + common + ram6 +
                                       ["--conversation-cache-spill-dir", str(spill),
                                        "--conversation-cache-disk-mib", "98304"],
                                       tok, list(prompts), a.max_new, spill))
            elif name == "new-disk":
                spill = spill_root / name
                results.append(run_arm(name, a.new, cfg, base + common + ram +
                                       ["--conversation-cache-spill-dir", str(spill),
                                        "--conversation-cache-disk-mib", "98304"],
                                       tok, list(prompts), a.max_new, spill))
            else:
                raise SystemExit(f"unknown arm {name}")
    finally:
        shutil.rmtree(spill_root, ignore_errors=True)
    Path(a.out).write_text(json.dumps({"targets": targets, "actual": [len(p) for p in prompts],
                                       "max_new": a.max_new, "results": results}, indent=1) + "\n")
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
