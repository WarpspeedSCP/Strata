"""serve/test_priority.py - the request-priority key and the engine's `TIER` query (no process, no GPU).

The hash is the C++ side's too: src/core/conversation_cache_test.cpp checks the same fixture.

    python -m unittest serve.test_priority -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import priority_token_hash  # noqa: E402


class PriorityKeyTest(unittest.TestCase):
    def test_the_hash_matches_the_engine(self):
        """src/core/conversation_cache_test.cpp asserts this same value for [1, 2, 3]."""
        self.assertEqual(priority_token_hash([1, 2, 3], 3), 0xC3F510BD5E16F7F6)
        self.assertEqual(priority_token_hash([1, 2, 3], 0), 1469598103934665603)   # the FNV offset basis
        self.assertEqual(priority_token_hash([-1], 1), priority_token_hash([0xFFFFFFFF], 1))   # ids as 32 bits

    def test_the_key_is_the_first_tokens(self):
        """The key covers the first PRIORITY_KEY_TOKENS ids, whatever the prompt's length."""
        kinds = (server.PRIORITY_KEY_TOKENS, server.PRIORITY_PROBE_STEP)
        self.assertEqual(kinds, (8192, 512))
        head = list(range(server.PRIORITY_KEY_TOKENS))
        self.assertEqual(priority_token_hash(head + [7, 8, 9], server.PRIORITY_KEY_TOKENS),
                         priority_token_hash(head, server.PRIORITY_KEY_TOKENS))


if __name__ == "__main__":
    unittest.main()
