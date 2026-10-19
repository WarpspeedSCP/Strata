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
| 182K | 5.97 GB image, 5.22 GB file | two stages, 2.43 GB + 2.79 GB |
| 240K | 7.6 to 8.1 GB image, 7.12 GB file | two stages |

A restore is admitted one stage at a time. For the 182K conversation, the stage 0 check asks for about 2.46 GiB plus the 1,024 MiB floor, and the stage 1 check asks for its own 2.8 GB after stage 0 is already in memory. The full host image is 5.97 GB across both stages. The session reader allocates a full `SavedConversation` image in host RAM, restores it to the GPUs, and then may retain the K/V in `ConversationCache` for the next park.

The resident expert set was 33.55 GiB and page-locked when possible. The prompt path borrowed about 6.98 GiB of host expert copies on top of that. The live conversation state and checkpoint state are additional.

The cache budget, physical-RAM admission, prompt-path borrow, and restore read are four separate decisions. The budget is an upper bound, not a reservation. Lowering it from 15 GiB to 8 or 6 GiB did not free the one roughly 6 GB image the cache already held; it only reduced how many images could be parked. At 15 GiB with one slot, the cache also held one image, so the reduction freed little. At 8 GiB and 6 GiB, one 182K image nearly fills the budget by itself.

## Design critique

The format and matching layer hold up. The sidecar matches exact token and image prefixes without reading K/V. Session files carry model and config identity. The writer uses O_DIRECT when the filesystem allows it. Checkpoint trimming keeps the shallowest, deepest, and pinned states. A taking restore erases the file, and a shallower prefix hit keeps it as a donor. The failures are in memory admission and policy, not in the on-disk format.

### The memory numbers

| Item | Measured or estimated |
|---|---:|
| Resident expert set | 33.55 GiB, page-locked when possible |
| Prompt-path host expert copies | 6.98 GiB |
| 182K host image | 5.97 GB |
| 182K stage files | 2.43 GB and 2.79 GB |
| Stage 0 read admission | about 2.46 GiB plus the 1,024 MiB floor |
| 240K host image | 7.6 to 8.1 GB |
| 182K retained K/V | about 5.5 GB when the cache budget allows |
| Cache budget | 6, 8, or 15 GiB, an upper bound |

Those items are decided by separate code paths. The cache budget is checked by `ConversationCache::make_room`. The physical floor is checked by `conversation_memory_admit` against `sample_host_memory`. The prompt borrow is laid out at startup. The restore read has its own `SessionReadLimits::admit` callback. Nothing owns the sum.

### 1. The disk tier is fed after RAM admission

`park_current_body` calls `make_room`, then the physical-RAM loop, then captures the image with `conversation_snapshot_save`, and only then calls `put`. The spill callback runs from `evict_oldest` when a later park needs room. A conversation that does not fit the RAM budget or the physical gate is skipped before it can be spilled.

The 240K pair shows the first failure. Conversation B needed 7,247 MiB plus the floor and only 6,334 MiB was available. It was never parked, so it never reached disk. The 182K real-history run shows the second. The image was parked and spilled, but the restore was refused.

The disk tier is therefore behind the gate it was meant to relieve. It helps only conversations that already fit in host RAM.

### 2. Alternating two conversations with one slot never spills

In the two-conversation real-history run, `new-disk` had one slot and two conversations. Each request hit the parked conversation in RAM before the outgoing one was parked, so no eviction happened. The arm wrote 5.5 GB at shutdown and restored nothing from disk during the run.

A disk tier with one slot and N conversations only sees a spill when a request misses and evicts the conversation that was active before it. For the common pattern of two agents taking turns, the disk tier does nothing for throughput.

### 3. Restore admission is per stage, not for the whole image

`ConversationSpillCache::load` calls `session_file_read` for stage 0 and then for each later stage. Each call gets its own `SessionReadLimits`, and each `admit` checks `session_read_peak_bytes` for that stage's file. For 182K, stage 0 is 2.43 GB and stage 1 is 2.79 GB. The refusal line says 2,461 MiB because that is stage 0, not the full restore.

The full host image is 5.97 GB. A check that passes for stage 0 does not reserve the memory for stage 1. The reader can allocate stage 0, then fail on stage 1, clear the image, and fall back. That is a safe failure but a memory spike, and it is not an admission test for the operation as a whole.

A total check before the first read, or a streamed reader, would fix this. With the current format the total is the sum of the stage file sizes plus read overhead, not one stage's peak.

### 4. Restore does not free RAM before allocating

The `spill_limits` admission closure only samples host memory and compares available bytes to the stage peak plus the floor. It does not call `conversations.take_reuse`, and it does not evict parked conversations. The RAM cache may hold one or more images, and the previous restore may have left retained K/V, while the new restore asks for another full image.

At 8 GiB the refusal saw 346 MiB available. At 6 GiB it saw 69 MiB. At 15 GiB under desktop load it saw 1.5 to 2.8 GiB. Evicting one unpinned parked image would have freed about 6 GB, and dropping retained K/V would have freed up to 5.5 GB. The restore path does neither before refusing.

There is a cost to evicting here: each eviction can spill another multi-GB file and add I/O. Dropping retained K/V only costs one recapture later. The policy should try the cheap release first, then evict, then refuse.

### 5. The cache budget is not a restore budget

At 182K one image is 5.97 GB. An 8 GiB cache can hold that image, and a 6 GiB cache can hold it with less than 0.5 GB left. A 15 GiB single-slot cache also holds one. Reducing 15 to 8 or 6 therefore did not free the image; it only reduced the number of images that could be parked. In the 6 and 8 GiB runs, the parked image and the resident expert set still consumed the machine.

The budget cannot make room for a restore. It can only decide whether a parked image stays. The memory that must move is the resident expert set, the prompt borrow, or the restore image itself.

### 6. Retained K/V is admitted by budget only

`ConversationCache::retain` checks `candidate.bytes() <= budget_ - bytes_` and stores the restored K/V for the next park. It does not check host availability. At 15 GiB it can keep about 5.5 GB after a restore when the budget has room, which is useful for the next switch and harmful to the next restore. At 8 GiB, if a parked image already occupies about 6 GB, the same candidate does not fit and is dropped.

A disk restore is a good place to skip retention or to require a physical floor. The next park can capture the K/V again, and a failed restore costs far more than a recapture.

### 7. A RAM restore failure does not fall back to disk

The disk image is chosen only when `spilled.tokens > best_ram` and `spilled.tokens > parked.tokens`. A RAM entry with the same prefix length wins the tie. If that RAM restore later fails validation or transfer, the request errors; it does not try the disk file.

The same shape appears in parking: a RAM entry can win even when the physical gate will refuse it, while a disk file of the same conversation would fit after the RAM entry is dropped. Token count is not a sufficient comparison when the two copies have different memory costs.

The selection should prefer a copy that can be admitted, and a failed RAM restore should retry the disk copy before falling back to the prompt.

### 8. Expert residency and the prompt borrow dominate the machine

The resident set was 33.55 GiB and the prompt path held about 6.98 GiB more in host expert copies. With the desktop workload, peak RSS in the completed 15 GiB runs reached 51 to 53 GB on a 60 GB machine, swap was in use, and one run froze.

`--resident-budget-gib` and `--no-prefill-borrow` are the direct levers for that memory. They are not spill-format changes. A first attempt at the 8 GiB disk arm with `--resident-budget-gib 28 --no-prefill-borrow` exited before READY; the log ends after the profile fill line and has no error. That run says nothing about restore. Isolate the two flags before treating either as a fix.

### 9. Disk policy is FIFO, with no free-space cap or dedupe

`ConversationSpillCache::enforce_budget` evicts the oldest entry by insertion order. `best` does not move a matched entry to the back, so a hit does not refresh it. A hot conversation can be evicted while a cold one stays.

The cap is a fixed byte count. It does not shrink when the filesystem is nearly full, and it does not reserve space for the session files. A write failure drops the spill, which is safe but loses the cache entry.

The sidecar stores every live token id as an int64. At 182K it was 1.38 MB, and 256 entries would be about 350 MB, outside the conversation-cache budget. The index is read at startup and held in memory.

`spill_all` at shutdown writes every parked entry without first checking whether an equivalent disk copy already exists. A restart or a crash can leave two files for the same prefix, and the older one is not removed until budget pressure.

### 10. What holds up

The exact-prefix sidecar, file identity checks, staged files, O_DIRECT writes, checkpoint trim, and take-versus-keep rule are sound. A streamed restore can reuse the existing stage filenames and identity checks; it does not need a new disk format.

## Changes worth making

- Stream the restore. Read each stage in bounded chunks and copy to the device as it is read, instead of materializing the whole `SavedConversation`. This removes the full-image peak and makes the per-stage admission question disappear. It is the main fix for high-context restores.
- Before a disk read, drop `reuse_` and evict unpinned parked entries until the total read peak plus floor fits. Do this only after the streamed path is not available, because eviction can spill more data.
- Capture directly to disk when parking is refused for budget or physical RAM. `conversation_snapshot_sources` already streams a `ConversationView` from the device to `session_file_write`, so the outgoing conversation does not need a host image. This is the change that lets the disk tier help the cases it currently cannot reach.
- Add a physical check to `retain`, or skip retention after a disk restore and on a low-memory host.
- Prefer an admissible copy when RAM and disk offer the same prefix, and retry the disk copy if a RAM restore fails.
- Make the disk cap `min(configured, free disk - reserve)`, evict by last use, and promote on a hit.
- Deduplicate spills by prefix, including the shutdown `spill_all` path.
- Measure `--no-prefill-borrow` and a smaller `--prefill` chunk separately. Both reduce host RAM; the first 28 GiB attempt did not produce data.
- Keep 15,360 MiB with 4 slots for three 100K conversations. For near-full 240K, one image is 7.6 to 8.1 GB, so a multi-slot RAM cache cannot hold several. The disk tier matters there, but it needs the capture-to-disk and streamed-restore changes above.

## Status after the memory fixes

The branch now has the following changes. They are measured on the same two builds and the same model/config, with the spill directory on the NVMe (`TMPDIR=/home/wscp/Strata-data/tmp`), not on the 31 GiB `/tmp` tmpfs.

- A disk restore checks the sum of the stage read peaks, not one stage at a time.
- Before a disk read it drops retained K/V and evicts unpinned parked conversations until the total plus floor fits.
- A disk restore does not retain a second host K/V copy.
- Parking refusal now writes the conversation from device K/V to disk with `conversation_snapshot_sources`; no host image is captured.
- Disk eviction uses `last_used`, and a successful load promotes the entry. Ties keep the older index.
- Both spill paths call `drop_superseded` before writing.

### Final measurements

| Case | Result |
|---|---|
| 131K synthetic, two conversations, 15,360 MiB / 1 slot | Cold 92.6 s and 93.2 s. The first 131K conversation restored 130,995 tokens in 2.76 s (0.34 s restore, the rest the 38-token tail); the second was refused at `4348 MiB plus the floor`. |
| 105K/110K/115K synthetic, 15,360 MiB / 1 slot | Cold reads completed. The 105K image parked at 3.53 GiB; later images direct-spilled. No full restore; every revisit reused only the 3,106-token shared root. |
| 182K/172K/139K real OMP histories, three conversations | Eight direct spills, 42,473 MiB on disk, no disk restores. Restore refused at 4,573–5,735 MiB plus floor. |
| 240K synthetic, two conversations | Direct spill 7,247 MiB in 3–12 s. Restore refused at 7,282 MiB plus floor. |
| 3K control | `old-default` and `new-default` outputs identical; no disk-tier line in `new-default`. |
| Unit tests | `conversation_spill_test` 85 checks; `conversation_file_test`, `conversation_cache_test`, `conversation_snapshot_test` pass. |

The 131K result is the scaled-back acceptance point. One 131K conversation is hot in RAM and restores without a full host image; the second one direct-spills and its full-image restore does not fit. Larger contexts serve cold and direct-spill, but their restores are refused at the current resident set.

Two operational notes from these runs:

- Without `--vram-reserve-later-mib 988`, the 15 GiB arm stalled at layer 3 with 502–604 MiB of VRAM free. The reserve is part of the benchmark configuration, not the spill code.
- The spill directory must be on a real disk. The benchmark harness previously used `/tmp`, which is tmpfs on this machine; a 7.2 GB direct spill there under 280 MiB available RAM stalled the engine. The same run completed when `TMPDIR` pointed at the NVMe.

### Revised target

Use `--max-context 131072` for the initial high-context configuration. At the measured resident set, one 131K image is about 4.2 GiB and fits beside the 1 GiB floor. A 15 GiB cache budget does not change that; the physical resident set does.

Accept:

- 131K cold reads, parking, and one hot-conversation restore.
- Direct spill for any context, including 182K and 240K.
- Cold fallback when a restore's read peak plus floor does not fit.

Do not promise:

- 182K or 240K full restores at 36 GiB resident without streamed restore.
- Multiple hot 131K conversations at the current resident set.
- 6 GiB or 8 GiB high-context restores.

### Next

The remaining restore ceiling is the full `SavedConversation` K/V allocation in `session_file_read`. The streamed reader below removes it; the write-back hot/cold cache remains the policy.

Session-tree dispatch and retention are recorded in [AGENT_SESSION_TOPOLOGY.md](AGENT_SESSION_TOPOLOGY.md). That idea is shelved until clients send session and parent identity; without it the server cannot tell a blocked parent from an independent request.

## Streamed restore

The streamed restore is implemented on this branch. It has two passes over each stage file:

1. `session_file_verify` reads the header, identity, metadata, K/V headers, and trailer hash, but allocates no K/V. It returns metadata and one header per K/V layer.
2. `session_file_stream` reopens the immutable file, skips the metadata, compares each K/V header to the verified header, and passes each layer to `conversation_kv_restore_stream`, which copies through a 16 MiB host buffer straight into the destination `QsaState`.

`ConversationSpillCache::prepare_stream` admits the sum of the streamed metadata peaks once, before any stage metadata is allocated. `load_stream` promotes the entry only after every stage streamed successfully. A selected entry is guarded against `drop_superseded` and budget eviction while the outgoing conversation is parked. `generate.cpp` uses only this path for disk restores; the old full-image `session_file_read`/`ConversationSpillCache::load` remains for tests and other callers.

### Measurements

The high-context cases are synthetic two-conversation runs made with `tools/switch_bench.py --targets A,B --max-new 4 --arms new-disk`, the same model/config, `--resident-budget-gib 36 --vram-reserve-later-mib 988`, and the spill directory on the NVMe (`TMPDIR=/home/wscp/Strata-data/tmp`). The harness builds each prompt from a shared system part plus a per-conversation marker, so the 3,106-token shared root is reused while the rest is unique. The 131K and 182K runs override `--max-context` to a value just above the target (131100 and 182100); the 262K run uses `--max-context 262144`.

| Case | Result |
|---|---|
| 131K synthetic, 15,360 MiB / 1 slot | Cold 92.91 s and 95.29 s. Revisits restored 130,995 and 131,026 tokens in 2.72–3.43 s. Two streamed disk restores, 1.63–1.65 s of the revisit; peak RSS `44,476,280 KiB`. |
| 182K/172K synthetic | Cold 128.79 s and 120.65 s. Revisits restored 172,019–182,052 tokens in 6.62–7.26 s. Four streamed disk restores, 2.03–2.19 s each; 6.0 GB on disk; peak RSS `44,831,848 KiB`. |
| 262K synthetic, `--max-context 262144` | Cold 192.64 s and 193.05 s. Revisits restored 262,001–262,042 tokens in 9.02–14.19 s. Four streamed disk restores, 2.92–3.02 s each; the two-stage file is 7,838 MiB; peak RSS `44,856,940 KiB`. |
| Layer-split spill smoke | `tools/spill_test.py`: 1,257 tokens reused, follow-up token IDs identical, streamed restore in 98.5 ms; 228 MiB file. |
| Default 3K control | `old-default` and `new-default` outputs identical; no `conversation cache disk` line. |
| Unit tests | `conversation_file_test` 218 checks; `conversation_snapshot_test` 4,845; `conversation_spill_test` 109; `conversation_cache_test` passes. |

The 262K restore raised peak RSS by about 0.38 GiB over the 131K run, not by the full 7.8 GiB image. The earlier 131K target and the full-image refusal results above describe the old reader. The streamed path restores at 262K under the same 36 GiB resident budget, with the 1,024 MiB floor and `--vram-reserve-later-mib 988`.

Do not promise:

- A restore when the metadata alone (about 0.8 GiB at 262K) does not fit beside the floor.
- Write-through disk writes; the cache remains write-back and writes on eviction, direct spill, and clean shutdown.
- Request prioritization, preemption, or session-tree dispatch; those are separate scheduling changes.
