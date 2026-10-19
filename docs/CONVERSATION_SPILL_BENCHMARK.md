# Conversation cache spill benchmark notes

This note records the configurations, context construction, results, and design questions from the conversation-cache spill work. It is raw material for a shorter report.

## What was tested

Two engines were built from the same source tree options:

- `origin/main` at `477ac13c`, the baseline.
- Branch `wscp/split-conv-cache-on-disk`, which adds the disk spill tier.

Both builds used Release, HIP gfx1100, `STRATA_PREFILL_MMQ=ON`, and the same `third_party/llama.cpp` checkout. An earlier baseline was built with `STRATA_PREFILL_MMQ=OFF`; those runs are not used because they changed both cold prefill and output tokens.

The model was Qwen3.8-Flash-Next UD-IQ4_XS with `--kv fp16`, `--max-context 262144`, `--spec 4`, MTP enabled, `--vision`, and `--resident-budget-gib 36`. The layer split was automatic across GPUs 0 and 1. `HIP_VISIBLE_DEVICES=0,1` and `STRATA_IQ_MT_MIN=1` were set for every run.

## Configurations

| Arm | Code | Conversation cache | Slots | Disk |
|---|---|---|---:|---|
| `old-default` | baseline | off | not used | none |
| `old-ram` | baseline | 15,360 MiB | 1 | none |
| `old-ram4` | baseline | 15,360 MiB | 4 | none |
| `new-default` | branch | off | not used | none |
| `new-ram4` | branch | 15,360 MiB | 4 | none |
| `new-ram6` | branch | 6,144 MiB | 1 | none |
| `new-ram8` | branch | 8,192 MiB | 1 | none |
| `new-disk` | branch | 15,360 MiB | 1 | 96 GiB |
| `new-disk6` | branch | 6,144 MiB | 1 | 96 GiB |
| `new-disk8` | branch | 8,192 MiB | 1 | 96 GiB |

Common engine arguments were:

```text
--serve
--pack /home/wscp/Strata-data/packs/unsloth-ud-iq4_xs
--native /home/wscp/Strata-data/gguf-ud-iq4-xs/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
--expert-profile /home/wscp/Strata/data/expert-profile.bin
--expert-cache auto
--prefill auto
--spec 4
--spec-min-p 0.5
--mtp /home/wscp/Strata-data/mtp/rt
--max-context 262144
--kv fp16
--resident-budget-gib 36
--vision
--prompt-cache 6
--conversation-cache-min-tokens 2048
--conversation-cache-min-free-mib 1024
--adapt-every 1000000
--layer-split auto
```

`new-disk` arms added a per-run temporary `--conversation-cache-spill-dir` and `--conversation-cache-disk-mib 98304`.

The config file currently uses `--conversation-cache-mib 14336`, one slot, `--conversation-cache-min-free-mib 1024`, and a 96 GiB disk cap. The benchmark arms override the RAM figure as shown above.

## Parameters and what they control

`--conversation-cache-mib` is a heap budget for parked conversation images. It is not reserved at startup. A conversation image is admitted only if its measured size fits the remaining budget. Larger budgets allow more images to stay in RAM; they do not make the restore path cheaper.

`--conversation-cache-slots` caps how many parked conversations the RAM cache holds. When the cap is reached, `make_room` evicts the oldest entry that does not hold a pinned checkpoint.

`--conversation-cache-min-tokens` skips parking conversations shorter than the threshold. All benchmark prompts were above it.

`--conversation-cache-min-free-mib` is the physical-RAM floor checked before parking and before reading a session file. The engine samples host memory and refuses when `available` is below the requested bytes plus this floor. This is separate from the heap budget, so a conversation can fit the budget and still be refused for physical memory.

`--conversation-cache-spill-dir` enables the disk tier. `--conversation-cache-disk-mib` caps the bytes on disk. The cap is not preallocated. Spill files grow to the image size, and the oldest spills are removed when the cap is exceeded. The sidecar holds token, image, checkpoint-length, and pin metadata; K/V is read only for a restore.

`--prompt-cache` controls in-session checkpoints. It is not the parked-conversation cache. A checkpoint carries running state, about 118 MB at this model, while the image's K/V is stored once.

`--resident-budget-gib` controls how much expert data is copied into RAM. In resident mode the pages are page-locked when the driver allows it. The rest is read from the model files. Lowering this frees RAM for the cache and restore path at the cost of file reads during prefill and decode.

`--prefill auto` chooses a prompt chunk size. The prompt path borrows GPU expert-cache slots and keeps a second host copy of those experts. On the tested layer split that was about 6.98 GiB of host RAM on top of the 33.55 GiB resident expert set. `--no-prefill-borrow` disables this borrowing, and `--prefill N` changes the chunk size.

`--vram-reserve-mib` and `--vram-reserve-later-mib` free VRAM for graphs and windows. They affect the GPU cache, not the host conversation-cache bytes.

`--adapt-every` controls expert-cache adaptation. It was set to 1,000,000 so the short benchmark runs would not adapt between requests.

`--spec`, `--mtp`, `--layer-split`, `--vision`, and `--kv` affect model execution and image size. The disk tier stores whatever the engine captured, with no compression or truncation.

## Context generation

### Synthetic long contexts

The system text was this sentence repeated 100 times:

```text
You are a coding agent working in a large repository. Read the files, run the tests, keep the change small, and report exactly what you changed.
```

Each conversation then had a unique lead-in such as `Benchmark conversation Alpha, topic distributed systems.`, followed by this paragraph repeated enough times to reach the target length:

```text
The committee reviewed the long agenda, the budget, the schedule and the open risks, and asked the staff to report back next quarter with a written plan.
```

The measured prompt lengths were 105,024, 110,015, and 115,006 tokens. The near-full pair used the same construction at 240,029 tokens each.

The synthetic text is repetitive. It gives exact lengths and distinct prefixes, but its expert routing and cache hit rates are not representative of a real coding history.

Each revisit appended the eight generated tokens, an end-of-turn token when needed, and a short user turn:

```text
Give three keywords for the text above, with one sentence each.
```

The second revisit used:

```text
Now list the two main risks, briefly.
```

### Real OMP histories

The real prompts came from this session:

```text
/home/wscp/.omp/agent/sessions/-RustroverProjects-cc-fkb-tools-rs/2026-10-18T18-20-59-849Z_01a1503e-de49-73a0-bec6-8a1c97b73af6
```

The source files were:

```text
FullReview.jsonl
FullReview/FullReview.AsmSpecReview.jsonl
FullReview/FullReview.TextScriptReview.jsonl
```

They contain a Rust review of `ccfkb_lib/src/asm/mod.rs`, `parse.rs`, `grammar.rs`, `print.rs`, the assembly format plan, and the related review reports. The records include user instructions, assistant text and thinking, tool calls, and tool results.

`tools/omp_history_prompts.py` rendered each file into a chat transcript:

1. `session_init.systemPrompt` became one `<|im_start|>system` block.
2. Each `message` kept text, thinking, tool-call arguments, and tool-result content.
3. Assistant messages used `<|im_start|>assistant`; user and tool-result messages used `<|im_start|>user`.
4. The transcript ended with `<|im_start|>assistant\n` so the engine would generate a reply.

The token counts were 182,520 for `FullReview`, 172,527 for `FullReview.AsmSpecReview`, and 139,296 for `FullReview.TextScriptReview`. The renderer preserves the real token content but is not OMP's exact provider template; tool results were folded into user turns.

The same eight-token answer and short user turn were appended for each revisit.

## Benchmark shape

Each arm was one engine process. There were no repeated identical requests inside a process.

For the three-conversation runs:

| Phase | Request |
|---|---|
| 0 | read each conversation cold |
| 1 | revisit each, with the first short user turn |
| 2 | revisit each again, with the second short user turn |

`max_new` was 8. The engine ran greedily. Each arm used the same token ids and follow-up chains.

The long synthetic run used three conversations. The near-full synthetic run used two. The real-history runs used two or three conversations as noted below.

## Results

### Long synthetic, about 100K to 115K

Matched builds, one run per arm, no additional desktop load:

| Arm | Cold | Revisit 1 | Revisit 2 | Peak RSS |
|---|---:|---:|---:|---:|
| `old-default` | 232.6 s | 228.1 s | 228.6 s | 51.5 GB |
| `old-ram` 1 slot | 234.5 s | 229.0 s | 228.7 s | 51.3 GB |
| `new-disk` 15 GiB / 1 slot | 234.5 s | 83.6 s | 83.5 s | 52.1 GB |
| `new-disk6` 6 GiB / 1 slot | 234.9 s | 82.3 s | 76.1 s | 52.7 GB |
| `new-ram4` 15 GiB / 4 slots | 234.4 s | 3.56 s | 2.39 s | 53.4 GB |

`new-disk` per conversation:

| Conversation | Old revisit | Disk revisit | Reused | Speedup |
|---|---:|---:|---:|---:|
| A, 105K | 73.03 s | 2.50 s | 105,017 | 29x |
| B, 110K | 76.23 s | 1.23 s | 110,022 | 62x |
| C, 115K | 79.29 s | 79.28 s | 3,106 | 1x |

The C miss was a physical-RAM admission refusal, not a disk read failure. The engine had no cached copy to spill, so it read C from the start.

Disk activity for `new-disk`: 6 spills, 4 disk restores, 6.78 GB written. Spills took 0.51 to 0.83 s. Restores took 0.92 to 2.10 s. Disk files were 3,161 to 3,295 MiB for the 105K to 110K images.

`new-ram4` held all three conversations and restored each in 0.6 to 1.6 s. It did not use the disk tier.

### Near-full synthetic, 240K

Two conversations at 240,029 tokens:

| Arm | Cold | Revisit 1 | Revisit 2 | Peak RSS | Disk |
|---|---:|---:|---:|---:|---:|
| `new-ram4` 15 GiB / 4 slots | 345.1 s | 170.4 s | 170.3 s | 52.8 GB | none |
| `new-disk` 15 GiB / 1 slot | 346.7 s | 170.8 s | 171.5 s | 53.1 GB | 7.12 GB |

Both arms restored conversation A in about 0.8 s. Both missed conversation B and re-read it in about 169 s. The second image could not be parked:

```text
skip parking (physical RAM admission; need 7247 MiB plus 1024 MiB floor,
              6334 MiB available, source meminfo; evicted 0, 0 still parked)
```

The disk arm wrote 7.12 GB but completed no disk restores, because B was never parked. Output tokens were identical between `new-ram4` and `new-disk`.

### Real OMP history, two conversations

`FullReview` 182,520 tokens and `FullReview.AsmSpecReview` 172,527 tokens:

| Arm | Cold | Revisit 1 | Revisit 2 | Peak RSS | Disk restores |
|---|---:|---:|---:|---:|---:|
| `new-ram4` 15 GiB / 4 slots | 133.7 s, 128.8 s | 2.27 s, 0.78 s | 0.72 s, 0.69 s | 52.8 GB | none |
| `new-disk` 15 GiB / 1 slot | 133.9 s, 127.0 s | 2.00 s, 0.82 s | 0.80 s, 0.76 s | 51.6 GB | 0 |

With two conversations, the disk arm never had to spill on a revisit. The returning conversation was taken from RAM before the outgoing one was parked. The disk arm wrote 5.5 GB at shutdown but restored nothing during the run.

The first `new-ram4` run of this pair completed while the machine froze under a desktop workload. That run is the source of the 52.8 GB peak above. The freeze is a data point about total memory pressure, not a disk-tier failure.

### Real OMP history, three conversations under desktop load

`FullReview` 182,520, `FullReview.AsmSpecReview` 172,527, and `FullReview.TextScriptReview` 139,296 tokens.

A desktop workload was running during these trials. The earlier two-conversation `new-ram4` run completed while the machine froze. The three-conversation run below completed after that; the desktop load was not held constant for every request.

| Arm | Cold | Revisit 1 | Revisit 2 | Peak RSS | Spills | Disk restores |
|---|---:|---:|---:|---:|---:|---:|
| `new-ram4` 15 GiB / 4 slots | 134.0, 127.4, 128.0 s | 3.81, 118.8, 132.4 s | 0.75, 125.3, 96.5 s | 52.1 GB | 0 | 0 |
| `new-disk` 15 GiB / 1 slot | 133.9, 127.6, 99.0 s | 246.6, 126.1, 95.2 s | 133.4, 125.7, 95.4 s | 51.6 GB | 2 | 0 |

The disk arm wrote 10.72 GB. It refused every restore:

```text
cannot read the matching spilled conversation
(session file: not enough RAM to read a spilled conversation
 (2461 MiB plus the floor needed)); keeping it
```

The 246.6 s request was a cold re-read under memory pressure.

### Smaller cache budgets at high context

The three real histories were rerun at 6 GiB and 8 GiB.

At 6 GiB:

- `new-ram6` had one slot and missed every revisit, as expected for a one-slot RAM cache with three conversations.
- `new-disk6` parked the 182K image at 5.98 GB, spilled it, and then refused the restore with the same 2,461 MiB plus floor message.
- The fallback cold read stalled at token 104,516. The stall report showed 43.2 GB resident, 1.5 GB in swap, and 69 MiB available; the watchdog stopped the engine.

At 8 GiB:

- `new-ram8` again missed every revisit.
- `new-disk8` completed the cold reads, then refused the first restore with the same 2,461 MiB plus floor message.
- Available RAM during the refusal was 346 MiB. The fallback cold read stalled at token 63,556 and the watchdog stopped the engine.

The 6 GiB budget was 6,144 MiB against a 5.98 GB image, leaving less than 0.5 GB of headroom. The 8 GiB budget left about 2.5 GB, which was still consumed by the live state, prompt-path borrow, and the restore allocation.

## Output behavior

The following comparisons are token-for-token:

- `old-default` and `old-ram` with one slot are identical. The one-slot cache drops every conversation before its revisit, so it reuses only the 3,106-token shared root.
- `old-default` and `new-default` are identical.
- `old-ram4` and `new-ram4` are identical in the 3K control.
- `new-disk` and `new-ram4` are identical for every request that both restored, at 3K and for the 100K and 240K cases.
- `new-disk` and `new-ram4` are identical for all 9 requests in the 3K control.

The RAM cache restore path itself is not token-identical to a cold read for these prompts. `old-ram4` shows the same divergence from `old-default` at 3K, so the disk tier does not introduce the difference. The likely cause is the checkpoint or live-prefix used by the cache and a different read path after resume; it is outside the disk-tier change.

## Sizes and memory accounting

Measured session files and images:

| Context | Image or file | Notes |
|---|---:|---|
| 105K | 3,161 MiB file | two stages |
| 110K | 3,295 MiB file | two stages |
| 182K | 5.97 GB image, 5,243 MiB file | two stages |
| 240K | 7.6 to 8.1 GB image, 6,790 MiB file | two stages |

A restore asks for about 2.3 to 2.5 GiB plus the 1,024 MiB floor before it allocates. The session reader allocates a full `SavedConversation` image in host RAM, restores it to the GPUs, and then may retain the K/V in `ConversationCache` for the next park.

The resident expert set was 33.55 GiB and page-locked when possible. The prompt path borrowed about 6.98 GiB of host expert copies on top of that. The live conversation state and checkpoint state are additional.

The RAM cache budget, the physical-RAM admission check, and the prompt-path borrow are three separate allocations. Lowering the conversation-cache budget from 15 GiB to 8 or 6 GiB did not make the restore fit, because the restore still had to allocate a full image while the expert set and prompt borrows were resident.

## Design observations

The disk format and matching path are doing their job. Sidecars make prefix matching cheap, session files use O_DIRECT when available, spill files are byte-identical to the session format, and checkpoint trimming removes states that are not the shallowest, deepest, or pinned.

The memory design has several weak points for high-context conversations.

1. The disk tier is downstream of RAM admission. A conversation must first fit the RAM budget and the physical gate before it can ever be spilled. At 240K, the second image was refused before it could reach disk. At 182K under load, the image was spilled but the restore was refused. A direct-to-disk path would not need the image to be resident first.

2. Restore allocates a full host image. The reader asks for the whole payload before copying to the GPU. A streamed reader that copies 16 MiB chunks from file to device would keep the host peak bounded and would remove the 2.4 GB admission requirement.

3. Retained K/V is not dropped under physical pressure. After a restore, the host K/V may stay in `ConversationCache` for the next park. The physical admission check does not clear that retained buffer before refusing. Dropping it would cost one recapture later but could avoid a miss now.

4. The prompt path duplicates expert data in host RAM. On this split it held about 6.98 GiB in addition to the 33.55 GiB resident set. `--no-prefill-borrow` and a smaller `--prefill` chunk are knobs worth measuring before changing the spill format.

5. Expert pages are page-locked. Locking 33.55 GiB improves latency but removes reclaim headroom under a desktop workload. `--resident-budget-gib` is the main lever for freeing that headroom.

6. The RAM budget and the physical floor are not coordinated. `make_room` reasons about `budget_`, not OS availability. A cache can be under budget and still unable to restore.

7. The disk cap is fixed and eviction is by spill age. A free-space-aware cap and LRU on hit would bound actual disk cost and keep the working set longer. The file bytes already track actual usage, so this is a policy change, not a storage-format change.

8. Checkpoints are trimmed well for disk size, but the restore path still restores the full image before mounting a checkpoint. Checkpoint-only or streamed restore would avoid loading K/V beyond the mount point.

## Changes under consideration

- Add a streamed disk restore that reads the session file in bounded chunks and writes directly to each stage's device buffers. This is the main fix for high-context restores.
- Add a streamed or direct spill path for images that do not fit the RAM budget. The existing session writer already accepts per-layer `SessionKvSource` streams.
- Drop retained K/V and retry the physical admission check before skipping a park or restore.
- Measure `--no-prefill-borrow` and a smaller `--prefill` chunk. Both reduce host RAM, at some prefill cost.
- Measure `--resident-budget-gib 28` for both RAM and disk arms. This frees about 8 GiB for the restore path.
- Make the disk cap `min(configured, free disk - reserve)` and evict by last use rather than spill age.
- Keep the current 96 GiB disk cap for capacity, but treat it as a cap, not a reservation.
- For three 100K conversations, 15,360 MiB with 4 slots held all three and restored in 0.6 to 2.3 s. For near-full 240K, one image is about 7.6 to 8.1 GB, so a multi-slot RAM cache cannot hold several. The disk tier matters there, but only if the restore path stops requiring a full host image.
