# Slot spillover to disk

The conversation cache keeps a parked conversation's K/V in RAM so the next turn continues without reading the
history again. When the cache has to evict one, the disk tier writes it as session files, and a later request with
the same token and image prefix reads it back. This branch implements that tier, including a streamed restore that
no longer builds the whole host image.

"Slot" here means a `--conversation-cache-slots` entry. One slot holds one parked conversation. The disk tier does
not add slots; it keeps what the RAM cache evicted.

## What a slot holds

A `SavedConversation` carries the live token ids and image keys, a chain of checkpoints, the K/V buffers, the
control-vector setting, and, on a layer split, one image per later stage. A checkpoint has ids, image keys, the
running state vectors (`gdn`, `ple`, `tails`, `dead`, `block_pos`), and a pinned flag.

`ConversationCache` keeps a deque of entries. `--conversation-cache-mib` is a byte budget checked by `make_room`,
and `--conversation-cache-slots` caps the entry count. Eviction drops the oldest entry that holds no pinned
checkpoint (`evict_oldest`). The budget is an upper bound, not a reservation; an image is admitted only when its
measured size fits the remaining budget.

Sizes from the benchmark runs:

| Context | Host image | Session file |
|---|---:|---:|
| 105K | not measured | 3,161 MiB |
| 110K | not measured | 3,295 MiB |
| 182K | 5.97 GB | 5.22 GB |
| 240K | 7.6 to 8.1 GB | 7.12 GB |
| 262K | not measured | 7,838 MiB |

A few long conversations do not fit a cache of a few slots, which is what the disk tier is for.

## The disk format

A spill is an ordinary session file per layer-split stage plus a small sidecar:

- `<dir>/strata-conv-<serial>.sess` for stage 0, `.s1.sess`, `.s2.sess` and so on for later stages. The format is
  `conversation_file.hpp`, the same one `SAVE` and `RESTORE` use. The file carries the model and config identity. At
  startup a file whose identity does not match is wiped and counted in `stale_files_wiped`.
- `<dir>/strata-conv-<serial>.meta` holds the live ids and image keys, each checkpoint's length and pinned flag, the
  stage file sizes, the control-vector setting, and `last_used`. Matching reads only this file.
- Before a spill, `conversation_spill_trim_checkpoints` keeps the shallowest checkpoint, the deepest one, and every
  pinned one, in order, and removes the same positions from every stage. The sidecar and the K/V layers stay
  consistent because the stages were split from one chain.
- Writes use O_DIRECT when the filesystem allows it. A written file is immutable; the reader reopens it.

The sidecar stores every live token id as an int64. At 182K that was 1.38 MB. The whole index is read at startup and
held in memory; 256 entries at that size would be about 350 MB, which is not part of the conversation-cache budget.

## Writing a spill

There are two paths.

The first runs on eviction. `ConversationCache::set_spill` installs a callback; `evict_oldest` hands it the entry it
drops, from either `make_room` or the physical-RAM admission loop. The callback trims the checkpoints, calls
`ConversationSpillCache::spill`, and logs the token count, stage count, and elapsed time. A failed write drops the
spill and leaves the RAM entry evicted.

The second runs when parking itself is refused, either for the cache budget or for the physical-RAM floor. In that
case `spill_current_from_device` prepares one metadata image per stage and `spill_sources` writes each stage's K/V
straight from the device through `conversation_snapshot_sources`. No host image is captured. Without this path the
disk tier would only see conversations that already fit in RAM, which is the opposite of what it is for.

Before a new conversation is parked, the request path drops parked copies the outgoing state supersedes, in RAM
(`ConversationCache::drop_superseded`) and on disk (`ConversationSpillCache::drop_superseded`).

The disk cap is `--conversation-cache-disk-mib`, a fixed byte count that is not preallocated. `enforce_budget`
evicts the entry with the smallest `last_used`; a successful load promotes the entry. A write failure drops that
spill.

The tier is enabled only when all of these hold: `--conversation-cache-spill-dir` is set, `--conversation-cache-mib`
and `--conversation-cache-slots` are positive, `--prompt-cache` is positive, and `--batch` is zero. The engine prints
one warning when a directory is given and one of them is not. With parallel requests (`--batch`) the batch slots
own their conversations and this tier stays off.

## Reading one back

Selection compares two matches. `conversations.best` looks at the RAM entries, `conversation_spill.best` at the
disk entries. Both use exact token prefix matching, and both require the image keys below the prefix to match
(`conversation_prefix_at`). The disk copy is used only when its prefix is strictly longer than both the RAM
cache's best match and the live or slot match; a tie stays where it is.

Admission happens before any K/V is allocated. `spill_limits` builds one `SessionReadLimits` per stage.
`prepare_stream` then verifies every stage's header, identity, metadata, K/V headers, and trailer hash without
allocating K/V, and admits the sum of the stage metadata peaks plus the configured free-memory floor once. The
older full-image path asked `session_file_read` for one stage at a time, which admitted stage 0 and only later
found that stage 1 did not fit.

The transfer is a second pass. `load_stream` reopens each immutable stage, compares each K/V header with the verified
one, and copies each layer through a 16 MiB host buffer into the destination `QsaState`
(`conversation_kv_restore_stream`). The whole `SavedConversation` is never materialized.

While the outgoing conversation is parked, the selected entry is guarded (`ConversationSpillCache::guard`), so
`drop_superseded` and budget eviction cannot remove the file the restore is about to read. The guard is released
when the request leaves the restore.

A successful stream promotes the entry's `last_used`. A taking restore erases the file, because the K/V has moved
into the session. A shallower prefix hit keeps it as a donor. A failed load leaves `last_used` unchanged.

The full-image `ConversationSpillCache::load` remains for tests and other callers, but `generate.cpp` uses only the
streamed path for disk restores.

## Measurements

The streamed restore numbers come from synthetic two-conversation runs made with
`tools/switch_bench.py --targets A,B --max-new 4 --arms new-disk`, the same model and config, a 36 GiB resident
budget, and the spill directory on the NVMe rather than tmpfs:

| Case | Cold read | Revisit | Streamed restore | Peak RSS |
|---|---:|---:|---:|---:|
| 131K, 15,360 MiB / 1 slot | 92.91 s, 95.29 s | 2.72 to 3.43 s | 1.63 to 1.65 s | 44,476,280 KiB |
| 182K / 172K | 128.79 s, 120.65 s | 6.62 to 7.26 s | 2.03 to 2.19 s | 44,831,848 KiB |
| 262K, `--max-context 262144` | 192.64 s, 193.05 s | 9.02 to 14.19 s | 2.92 to 3.02 s | 44,856,940 KiB |

The 262K run wrote 7,838 MiB in two stages and raised peak RSS by about 0.38 GiB over the 131K run, not by the file
size. A layer-split smoke test (`tools/spill_test.py`) restored 1,257 tokens in 98.5 ms from a 228 MiB file with
identical follow-up token ids.

For comparison, the full-image reader before this change needed 4.2 GB at 131K. When RAM was tight it refused the
restore at 4,348 MiB plus the floor and the request re-read the prompt. A 105K conversation took 83.6 s on its
revisit in the one-slot disk arm, against 3.56 s in a four-slot RAM arm.

The tier does nothing for the common two-conversation pattern when both fit in one slot. The revisit hits the RAM
copy before the outgoing conversation is parked, so no eviction happens and nothing spills. A run with two real
histories and one slot wrote 5.5 GB at shutdown and restored nothing from disk during the run.

At 240K, a direct spill wrote 7,247 MiB in 3 to 12 s. The restore then asked for 7,282 MiB plus the floor and was
refused. Direct spill gets the conversation to disk; it does not make the later read fit.

## Limits

- A restore needs its streamed metadata plus the 1,024 MiB floor. At 262K the metadata alone is about 0.8 GiB. If
  that does not fit beside the floor, the request falls back to a cold read. The streamed path removed the
  full-image peak, not the metadata.
- `--batch` disables the tier. Parallel slots keep their conversations in their own sessions.
- The disk cap is a fixed byte count. It does not shrink when the filesystem is nearly full, and it does not
  reserve room for the next file.
- Shutdown writes every parked entry through `spill_all`. That path does not check for an existing file with the
  same prefix.
- Selection is by prefix length. The longer copy wins even when the other copy would be cheaper to admit.
- The format keeps the checkpoint trim, the identity checks, and O_DIRECT. There is no compression, truncation, or
  deduplication.
- The tier is host code only. The unit tests run it without a GPU.

## Verification

`conversation_spill_test` (109 checks), `conversation_file_test` (218), `conversation_snapshot_test` (4,845), and
`conversation_cache_test` pass. `tools/spill_test.py` covers the layer-split path: it spills, matches, streams the
restore, and compares the follow-up tokens with a run that never spilled. The 3K control compares `old-default` and
`new-default` token for token and produces no disk-tier line.
