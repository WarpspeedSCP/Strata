# Agent session topology scheduling

Status: idea, not implemented, shelved. This note records a design for later; it is not a plan. The tier query its
dispatch half needed now exists (`TIER`, `--priority-admit` in docs/BATCHING.md); the tree metadata does not.

## Why

Agent work is a tree, not a flat stream:

- A root session starts a turn.
- That turn can spawn child sessions.
- The parent waits for its children and then resumes.
- Siblings are independent and can run in any order.

The current server sees only prompt token ids. It does not know which request is a parent, which is a child, or which parent is waiting on which child. That makes topology-aware priority unsafe to add by guessing.

The possible payoff is lower latency and fewer cold writes:

- A parent blocked on children has no runnable turn, but its cache state is the next join.
- Keeping that parent in RAM through a long child run avoids writing it to disk and reading it back.
- Siblings can proceed independently, so the scheduler has useful choices even while the parent waits.

The spill benchmark measured the write sizes this would avoid: about 4.2 GiB for a 131K conversation and 7.2 GB for 240K. Without topology, every eviction can write that much again.

## What the scheduler sees today

`serve/server.py` runs one sequence at a time behind a control-line FIFO. With `--batch` it keeps a waiting list and has:

- `_admit_next()`: with `--priority-admit`, the engine's class first (live, then hot, then cold), and short prompts
  before long ones when `STRATA_ADMIT_SHORT_FIRST` is set. Aging (`STRATA_PRIORITY_AGING_S`, default 30 s) is
  evaluated when the order is decided, so a waiter reaches class 1 after that long and class 2 after twice it.
- `_preemption_waiting()`: a prompt read gives way at a chunk boundary (`BYIELD`) to a waiting request of a higher
  class, or to one of its own class whose prompt is under half as long.
- `YIELDS_MAX = 2`: a request's prompt read yields at most twice.
- `--admit-max-wait`: a long request that waits long enough counts as short.

The engine is the only component that knows the conversation tiers:

- live: the prompt starts with the current live ids.
- hot: a RAM-parked conversation matches.
- cold: a disk sidecar matches.
- miss: no cached prefix.

`ConversationCache::best` and `ConversationSpillCache::best` already compute those matches from in-memory metadata.

The read-only `TIER` query exposes the first of these (live 2, hot 1, cold/miss 0): the server sends the hashes of the
prompt's first 8,192 tokens at 512-token boundaries (the key in `include/strata/core/priority.hpp`, repeated in
`serve/server.py`) and the engine compares them with the live session, each batch slot's held ids and checkpoints, and
the parked conversations. It changes no state, and the prompt-read loop answers it between chunks, so a live request
can ask while a cold read holds the main loop. The server does not wait for the answer: the request queues at once
and the class raises its waiting entry when it arrives. Disk sidecars are not walked: a disk-only match stays cold. It
says nothing about which parked conversation belongs to which session - that is the part this note is about.

## What the client would need to send

A reliable tree needs explicit fields:

- `session_id`
- `parent_id` (empty for a root)
- `turn_id`
- tree root id
- optional join policy: all children or first child

A header or request-metadata block is enough. Prompt-prefix inference is not enough: two siblings can share the same system prompt and tools, a retry has the same prompt, and a parent's later turn includes child output. A prefix match cannot tell those apart.

Without these fields the scheduler can only guess, and a wrong guess can invert priorities: a parent may be treated as a cold independent request and evicted, or a child may be mistaken for a parent and protected while it is blocked on a tool.

## Two priorities

The design separates two decisions:

1. **Dispatch priority**: which runnable turn gets the control lines or a batch slot.
2. **Retention priority**: which parked conversation stays in RAM.

A blocked parent is not runnable. It should not be dispatched. It should often be the last entry evicted.

### Dispatch

Only runnable turns are eligible. For those:

1. Live prefix first, then hot, then cold, then miss.
2. Longest reusable prefix before a shorter one.
3. Shorter expected time to first token before a longer one.
4. Across trees, round-robin or fair-share.
5. Within a tree, depth-first is a reasonable default: finish the active leaf path, then resume parents as children finish.

The server would need a read-only `MATCH` or `TIER` query, or a small cache-status mirror. A `MATCH` query must not restore anything or change LRU state. If the engine is busy reading a long prompt, the answer can wait for a chunk boundary.

`TIER` answers the class only, and `--priority-admit` uses it for rule 1 and for the prompt-read yield. Rules 2-5
(prefix length, expected time to first token, fair-share across trees, depth-first inside a tree) need the tree
metadata this note is about.

### Retention

The cache policy uses the tree:

- Protect the ancestors of every active session.
- Protect the current root and pinned shared prefixes.
- Evict completed branches and leaves first.
- Do not evict a protected parent merely to park an independent sibling. Direct-spill the sibling, or stream it later.
- Keep a byte cap on protected entries. If the active tree is larger than the cap, spill the least valuable protected entry once, then stream it on resume. Do not rewrite the same parent on every child turn.

With write-back, a protected parent is written only when it is actually evicted or at clean shutdown. If it must be evicted, write once and stream it back when the join needs it. That is the write reduction topology can provide.

## Preemption and starvation

Strict live > hot > cold > miss will starve cold or background work. The design uses two controls:

- Aging: a request that waits past a deadline moves up one class.
- Per-request preemption budget: a request may yield at most N prompt-chunk boundaries or T milliseconds of read time. Once the budget is spent, it runs without further yields. `YIELDS_MAX = 2` is a starting point, not a final value.

Rules:

- Preempt only at prompt-chunk boundaries and slot admission, never inside a decode window.
- A blocked parent cannot be preempted; only its retention is affected.
- A child waiting for a tool result becomes runnable when the result arrives. Its parent's retention priority must not block it.
- Fair-share across trees prevents one deep tree from taking every slot.
- A request whose preemption budget is spent still makes progress; priority is not a lock.

## Why it is shelved

The required tree metadata is not in the API today. Adding a scheduler that infers parent/child relationships from prompts would be fragile and could make latency worse. The safe prerequisite is a client that identifies sessions and turns.

There was a second prerequisite: the server needs the engine's live/hot/cold classification. That now exists (`TIER`,
`--priority-admit`), but tier priority without topology still churns parents during child runs: a parent's parked copy
and a cold agent read can both be hot by prefix, and only the client knows which is a join. Topology without tier
priority would not know which parked copy is useful.

## If revisited

1. Add `session_id`, `parent_id`, and `turn_id` to the request API or headers. Keep them optional; requests without them stay on the current FIFO/short-first path.
2. ~~Add a read-only tier query to the engine~~: done (`TIER`, `--priority-admit`); a longer prefix or expected TTFT would still need more metadata.
3. Extend `_admit_next()` with class and aging under the tree rules: class and aging are done; fair-share across trees is not.
4. Add retention protection in the conversation cache: ancestors of active sessions, root, pinned prefixes, with a byte cap.
5. Add a per-request preemption budget and make it observable.
6. Measure queue wait by class, cold writes per session, evictions, restores, preemptions, and stalls. Compare against the current scheduler on the same prompts.

## Non-goals

- No inference of the tree from prompt text.
- No preemption inside a decode window.
- No write-through cache; the write-back model stands.
- No change to the disk format or the exact-prefix matching rules.
- No claim that topology improves throughput without measurements; the expected gain is fewer cold writes and lower join latency.
