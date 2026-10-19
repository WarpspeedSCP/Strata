# Request priority: measured latency

Measured on one machine (2x AMD Radeon RX 7900 XTX, 60 GiB RAM) with the repo's HIP build
(`build-hip/strata`, commit `119bb1c4`) and the model from `strata-unsloth-ud-iq4_xs.json`
(Qwen3.8-Flash-Next, UD-IQ4_XS). The numbers are a scheduling measurement, not a throughput claim, and
they are cold-expert numbers: see [the cost table](#what-costs-the-most) and the note at the end.

## What was measured

`--priority-admit` on and off, same prompts and same engine:

| Setting | Value |
|---|---|
| batch slots | 2 (`"parallel": 2`) |
| prompt chunk | `--prefill 1024` (the config's `auto` chose 8,192: see below) |
| read pieces | `STRATA_PIPED_READ_PIECE=1024` (a layer-split read is one run otherwise, and cannot yield) |
| expert cache in RAM | `--resident-budget-gib 8` (the config's 36 GiB does not fit this machine's free RAM today) |
| conversation cache | 8,192 MiB, 8 slots |
| server query timeout | default (`STRATA_PRIORITY_QUERY_S=0.10`, unused by requests now) |

The prompts are real: the live conversation is a slice of an omp parent session (35,157 tokens available);
the cold reads are slices of its child-agent transcripts (139,500 / 116,032 / 33,880 / 90,618 tokens), a
different slice for every trial so no cold prompt is ever a cache hit.

Each trial:

1. a warm request sends the live context, which parks that conversation in RAM;
2. a cold request starts reading a 6,012-token slice of a child transcript;
3. 0.8 s later the live conversation's next turn arrives (the same context + the reply + an instruction);
4. both requests' completion times are recorded.

Two shapes were measured:

- **class decides**: the live turn is 3,260 tokens, over half the cold read, so the old under-half rule
  (`BYIELD` when the waiting prompt is under half the read) cannot make the read give way; only the
  engine's class can.
- **length control**: the live turn is 860 tokens, under half, so #656 alone already yields; the class
  must not make it worse.

Three trials per arm, alternating arms. The engine's `TIER` answers were recorded: every on-arm trial
classified the cold read `0` and the live turn `1` (hot); the warm request was `2` (live) or `1`.

## Results

Follow-up = the live conversation's next turn; cold = the agent-style read. Times are seconds.

| Trial | class decides off | class decides on | length control off | length control on |
|---|---:|---:|---:|---:|
| rep 0 follow | 22.59 | 12.35 | 9.46 | 9.82 |
| rep 0 cold | 23.33 | 23.94 | 24.37 | 25.11 |
| rep 1 follow | 21.71 | 12.41 | 10.91 | 9.22 |
| rep 1 cold | 22.47 | 23.89 | 26.27 | 26.82 |
| rep 2 follow | 23.31 | 23.47 | 9.38 | 9.27 |
| rep 2 cold | 24.08 | 36.13 | 24.77 | 24.60 |
| **follow median** | **22.59** | **12.41** | **9.46** | **9.27** |
| follow mean | 22.54 | 16.07 | 9.92 | 9.44 |
| **cold median** | **23.33** | **23.94** | **24.77** | **25.11** |
| live turn finished first | 0/3 | 3/3 | 3/3 | 3/3 |

- **class decides**: the live turn's median wait falls **22.59 s -> 12.41 s (-10.2 s, -45%)**, and it
  finishes before the cold read in all three on-arm trials (none off). The cold request pays
  **+0.6 s** median (23.33 -> 23.94) for being interrupted and resumed.
- **length control**: unchanged within noise (9.46 -> 9.27 s); the old rule already handled it.
- rep 2 on is an I/O outlier (the cold read took 36.1 s); the live turn still finished first, in 23.5 s.
  The median, not the mean, is the fair summary.

![Live turn and cold read latency, priority off versus on](request-priority-latency.svg)

The engine-side trace of one on trial shows the mechanism working:
`send> TIER ...` at the live turn's arrival, `send> BYIELD 0` at the next boundary,
`ctl< solo YIELDED 0 2048` and `ctl< solo DONE ... cancel ... 2048` before the live turn is admitted.

```mermaid
sequenceDiagram
    participant C as Cold request
    participant S as Server
    participant E as Engine
    C->>E: GEN, 6,012 tokens in 1,024-token pieces
    Note over E: piece 1, ~3.7 s
    S->>E: the live turn arrived 0.8 s in: TIER query
    E-->>S: class 1, at the piece boundary
    Note over E: piece 2, ~3.7 s
    S->>E: BYIELD (the live turn is waiting)
    E-->>S: YIELDED 0 2048, DONE cancel
    S->>E: BGEN for the live turn (3,227 of 3,260 reused)
    E-->>S: the live turn's 16 tokens, answered at ~12.4 s
    S->>E: BGEN for the cold request, resumes from 2048
```

## What costs the most

Measured from the engine log over the final run's cold reads (6,010-6,013 tokens each):

| Cost | Measured |
|---|---|
| Cold prompt read | 18.0-22.6 s for ~5,000 new tokens, **246-282 tok/s** (median 276) |
| Expert weights moved for it | **27.1 MB per new token** (median), 135-167 GB per 6,012-token prompt |
| Storage read for it | 0.1-0.8 GB per request (the rest comes from the page cache / resident experts) |
| One read piece | 1,024 tokens = **~3.7 s** at 276 tok/s |
| Preemption delay | **~2 pieces (~7.4 s)**: the class answer lands at a piece boundary, `BYIELD` is taken at the next |
| Live turn's own admission | restore 14-60 ms, slot copy 30-60 ms, 7-55 new tokens, 16 decode tokens |
| Live turn's decode | ~0.4-0.7 s at 37-45 tok/s; 1-2 s when the cold slot decodes beside it |
| Cold request's penalty | +0.6 s median (23.33 -> 23.94) |

So the dominating cost is **the cold prompt's expert traffic**, not the scheduler: one cold request moves
more expert bytes (135+ GB) than the machine has RAM. The scheduler's own cost is the preemption
granularity (two 1,024-token pieces) and the live turn's restore and decode.

### The configuration that made it look worse

The first attempts used the config's `--prefill auto`, which chose an **8,192-token chunk**. With an 8 GiB
expert budget the engine warned:

```
a prompt chunk of 8192 tokens lends 1557 cache slots to the prompt path, but only 0 of
their experts fit in RAM: the others are read from the SSD on every chunk, and prompts
can read ~3x slower than with --prefill auto.
```

A 6,012-token prompt is then a **single chunk**, so there is no boundary to preempt at, and the log showed
`the OS read 62,691.9 MB from storage (43,411 major faults)` with reads at 15-97 tok/s. With
`--prefill 1024` the same prompts read at ~276 tok/s, storage reads fell to 0.1-0.8 GB, and the class
could take effect at a boundary.

The 1,000+ tok/s prefill in this machine's older logs is the warm case: 33.55 GiB of experts resident,
99% GPU hit, 2,499 tokens in 2.36 s (1,058 tok/s). These runs are cold by construction (a new transcript
slice every trial) and with a smaller resident budget, so their absolute times are larger; the relative
saving is what the scheduler contributes.

## Limits

- The saving is bounded by the read's piece size and by the read's expert cost. On a warm expert cache
  (1,000+ tok/s) a 1,024-token piece is ~1 s, so the same policy should save proportionally less time in
  absolute seconds but the same share of the wait.
- A live prompt shorter than one 512-token probe is class 0 by design: nothing to recognise.
- On a layer split with pipelined groups a prompt read is one run unless `STRATA_PIPED_READ_PIECE` (or
  `STRATA_PIPED_CONCURRENT=1`) makes it piecewise; without a boundary the `TIER` answer still orders the
  admission, but the running read cannot give way. One GPU's `--batch` read is piecewise by default.
- There is no decode preemption and the cache's write-back/LRU policy is unchanged.
- Three trials per arm on one machine; treat the medians as an order of magnitude, not a contract.

## Reproduce

The harness was ad hoc (not committed); the parameters above and these arguments reproduce it:

```
python priority_bench_real.py --reps 3 --live 3200 --live-control 800 --cold 6000 \
    --prefill 1024 --read-piece 1024 --resident-gib 8 --cache-mib 8192
```

It starts the real `StrataEngine` and `Service` from this repository, sends the chat requests over HTTP,
and records each request's wall time and the engine's `TIER` classes.
