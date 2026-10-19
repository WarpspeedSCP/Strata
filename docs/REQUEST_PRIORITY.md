# Request priority

`--batch` admits one prompt read at a time. A long cold read can hold the control lines while the next turn of the
live chat waits for it. The engine already knows which conversations are live, parked in RAM, or held by a batch
slot; the server had no way to ask. This change adds a read-only query for that answer and uses it to order
admissions and to decide which prompt reads give way.

The measurements are in [REQUEST_PRIORITY_BENCHMARK.md](REQUEST_PRIORITY_BENCHMARK.md).

## What the server knew before

A request waits for the control lines in `_take_control`, recorded as an entry in `wait_lens`. Two rules used that
list:

- `_admit_next` put a prompt of at most `STRATA_ADMIT_SHORT_FIRST` tokens before longer ones, with arrival order
  inside each group, and treated a longer waiter as short once it had waited `STRATA_ADMIT_MAX_WAIT_S`.
- `_preemption_waiting` (the #656 rule, `_shorter_waiting` before this change) let a running read give way at a
  chunk boundary to a waiter whose prompt was under half the read.

Both rules looked at prompt length and arrival only. The live conversation's next turn and a cold agent read of the
same length were treated the same, and a live turn longer than half the cold read waited for the whole read.

The engine holds the missing information. It has the live session, each batch slot's held ids and checkpoints, and
the parked conversations in `ConversationCache`. Comparing a prompt against those is a token and image comparison,
not a K/V read.

## The key

A `TIER` query carries hashes of the prompt's first tokens, computed the same way on both sides
(`include/strata/core/priority.hpp`, and `priority_token_hash` in `serve/server.py`):

- `kPriorityKeyTokens` is 8,192 and `kPriorityProbeStep` is 512. The server probes at 512, 1,024, and so on up to
  the smaller of the prompt length and 8,192.
- The hash is FNV-1a 64 over the int32 ids, with the high half folded into the low half after each multiply. The
  fixture `[1, 2, 3]` is `0xc3f510bd5e16f7f6`; `conversation_cache_test` and `serve/test_priority.py` both assert it,
  so the two loops cannot drift apart.

The engine compares a candidate at the deepest 512-token boundary its own length reaches, not at the prompt's
length. A 6,000-token parked conversation is therefore matched by the probe at 5,632 tokens if its ids stop short of
6,144. A candidate shorter than 512 tokens has no boundary and stays class 0.

The key matches exact bytes. Two prompts that share a boundary and differ later can hash the same. The class only
changes queue order and which read gives way, never what is restored or computed. A near miss costs position, and
aging bounds how long that costs.

## The classes

| Class | What it means |
|---:|---|
| 2 | the live session's ids (`live_ok` is true only between requests) |
| 1 | a batch slot's held ids or checkpoints, or a parked conversation in RAM |
| 0 | none of those |

A next turn that arrives while another request is reading usually matches a parked copy or a slot, so it is class 1
rather than 2. The benchmark recorded exactly that: every live follow-up was class 1 and every cold read class 0.

Disk sidecars are not walked. A disk match would only lead to a restore that reads the file anyway, and walking the
sidecar index on every query would add the disk tier's metadata cost to a scheduler path. A conversation that exists
only on disk stays class 0.

## The protocol

The server sends one line per request:

```text
TIER <seq> <probe-count> <length>:<hash> ...
```

The engine answers with one line:

```text
TIER <seq> <class>
```

`answer_tier` in `src/program/generate.cpp` parses the probes, walks the live session, the batch slots' ids and
checkpoints, and `ConversationCache::for_each_prefix`, and prints the class. It reads state only. No restore, park,
eviction, or `last_used` change happens on this path.

The line is handled in four places:

- the main command loop, between requests;
- the concurrent piped read's `in_lines` scan;
- the piecewise piped read's scan;
- the single-run read, through a `Prefill::stop_at_chunk` hook that answers queued `TIER` lines between chunks and
  returns false so the read continues.

The last handler matters on a layer split with pipelined groups, where a prompt read is one run and has no BYIELD
scan. The answer still arrives while the read is in flight, which lets it order the admission that follows. The read
itself cannot give way on that path.

## The server side

`Service.run` sends the query with `priority_query_start` and lets the request queue at once. It does not wait for the
answer. A client-supplied `strata_priority` is always dropped, so the class comes only from the engine.

The waiter is a small dict: sequence number, an event, the class once known, and the waiting entry it belongs to.
`_take_control` registers its entry with the waiter, applying a class that already arrived. `_pump` routes
`TIER <seq> <class>` by sequence, records the class, and if the request is still waiting, sets `entry[3]` under
`slot_cv` and notifies. An answer that arrives after the request was admitted, or after `priority_forget` ran, finds
no waiter and is dropped. A pump from a replaced engine is ignored (`self.proc is proc`), because sequence numbers
start again after a restart.

The synchronous `priority_query` remains for tests and for callers that want the class in hand. Requests do not use
it, and `STRATA_PRIORITY_QUERY_S` (0.10 s) bounds only that helper.

## The scheduler

`_admit_next` orders first admissions by class. Inside a class it keeps `STRATA_ADMIT_SHORT_FIRST` and arrival.
Aging is evaluated when the order is decided, from each entry's arrival time: a waiter reaches class 1 after
`STRATA_PRIORITY_AGING_S` (default 30 s) and class 2 after twice that. The entry's stored class is never rewritten.
With no class waiting and `STRATA_ADMIT_SHORT_FIRST` at zero, `_admission_ordered_locked` returns false and
admission is the lock's arrival order, as before.

`_preemption_waiting` lets a prompt read give way at a chunk boundary to a waiting request of a higher class, or to
one of the same class whose prompt is under half the read. A live read gives way only to another live waiter whose
prompt is under half the read. A hot read gives way to a live waiter, and to a hot one under half the read; it does
not give way to a cold one. `YIELDS_MAX` still limits a request to two yields. Decoding is never interrupted.

The feature is off by default. `--priority-admit` or `"priority_admit": true` turns it on. `main()` logs once and
keeps it off when there is no `--batch` or when the engine object has no `priority_query`. With the flag off, no
query is sent, no entry carries a class, and the admission order and BYIELD decisions are the ones from before the
change.

## What the measurements show

In the real-engine run, a live follow-up behind a 6,012-token cold read waited 22.6 s with the feature off and
12.4 s with it on, a median over three trials. The cold request paid 0.6 s more. A short follow-up was unchanged at
about 9.4 s, because the under-half rule already covered it.

The cold prompt read is the expensive part: about 27 MB of expert weights per new token, 135 to 167 GB for the
request, 18 to 22 s at 246 to 282 tok/s. The scheduler's own delay is the preemption granularity: with 1,024-token
pieces, the class answer lands at one boundary and BYIELD is taken at the next, so about 7.4 s pass before the live
turn can start. On a warm expert cache a piece is about 1 s, so the same policy should save fewer absolute seconds
but the same share of the wait.

## Limits

- There is no session tree. A parent waiting on children and an independent cold request can both match a parked
  conversation, and only the client knows which is the join. [AGENT_SESSION_TOPOLOGY.md](AGENT_SESSION_TOPOLOGY.md)
  records what the API would need to send; that work is shelved until clients send it.
- The order uses the class, the short-first threshold, arrival, and aging. It does not compare reusable prefix
  lengths, expected time to first token, or fair-share across trees.
- Aging changes the admission order, not the yield test. An aged cold waiter does not interrupt a live read.
- A prompt under 512 tokens, a timeout, a dead engine, or a missing match all produce class 0. There is no retry.
- A read with no boundaries still gets the class but cannot give way. On one GPU a batch read is piecewise by
  default; on a layer split with pipelined groups it needs `STRATA_PIPED_READ_PIECE` or
  `STRATA_PIPED_CONCURRENT=1`.
- Two branches that share a 512-token prefix can be confused. The consequence is queue order and one yield decision,
  not a wrong restore.

## Verification

`serve/test_priority.py` covers the hash fixture, the probe construction, the non-blocking start, a late answer that
raises a waiting entry, `priority_forget`, and the `Service.run` wiring. `serve/test_admit_order.py` covers class
order, aging, the preemption tests, and the off-by-default path.
`serve/test_parallel.py::test_a_hot_follow_up_preempts_a_long_cold_read` runs the real server over a fake engine that
answers `TIER` in both of its stdin readers, including during a prompt read.
`src/core/conversation_cache_test.cpp` checks the hash fixture and `for_each_prefix`. The real-engine numbers are in
the benchmark note, with the machine, the configuration, and the per-trial figures.
