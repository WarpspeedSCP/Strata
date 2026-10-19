// include/strata/core/priority.hpp - a prompt's identity for request priority: the same key on both sides of the
// `TIER` query.
//
// **THE SERVER ASKS, THE ENGINE ANSWERS.**  The server knows a request's prompt before it is sent, and the engine
// knows which conversations are live, parked in RAM, or held by a batch slot.  One hash of the prompt's first
// tokens, computed identically on both sides, lets the engine classify a prompt from state only it has without
// sending the prompt twice or tracking prefixes in the server.
//
// **THE FIRST 8,192 TOKENS, IN 512-TOKEN PROBES.**  The first tokens are the conversation: a system prompt and a
// chat's history.  Every probe boundary at or below a candidate's length is a prefix both sides can hash, so a
// 200K-token prompt is still one 8K-token comparison, and a candidate is matched at the longest boundary its own
// length reaches.  A candidate shorter than one step classifies as no match; probes past the key length are capped.
//
// **EXACT BYTES, NOT A SEMANTIC PREFIX.**  Two prompts that share a boundary but differ later can hash the same,
// so a request may be classified hot when its conversation is not (or a conversation's branch differs).  The class
// only orders admissions and prompt-read yields, never a cache restore, and aging bounds starvation, so a near miss
// costs queue order and nothing else.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

inline constexpr size_t kPriorityKeyTokens = 8192;   ///< first tokens that classify a prompt
inline constexpr size_t kPriorityProbeStep = 512;    ///< hash probes at 512, 1024, ..., 8192

/// FNV-1a 64 with a final fold of the high half: the `ids[0..n)` prefix's key.  `serve/server.py` repeats this loop
/// in Python (`priority_token_hash`), so a change here is a change there; the fixture [1, 2, 3] hashes to
/// 0xc3f510bd5e16f7f6 in both.
inline uint64_t priority_token_hash(const int32_t* ids, size_t n) {
    uint64_t h = 1469598103934665603ull;             // FNV-1a 64 offset basis
    for (size_t i = 0; i < n; ++i) {
        h ^= uint32_t(ids[i]);
        h *= 1099511628211ull;                       // FNV prime
        h ^= h >> 32;
    }
    return h;
}

}  // namespace strata::core
