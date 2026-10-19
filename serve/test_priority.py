"""serve/test_priority.py - the request-priority key and the engine's `TIER` query (no process, no GPU).

The hash is the C++ side's too: src/core/conversation_cache_test.cpp checks the same fixture.

    python -m unittest serve.test_priority -v
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, StrataEngine, priority_token_hash  # noqa: E402


def consume(gen):
    """The generator's return value (a _take_control's granted flag)."""
    while True:
        try:
            next(gen)
        except StopIteration as s:
            return s.value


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


class FakeProcess:
    """The engine's pipes without a process: `stdin` records the server's lines, `stdout` yields the test's."""

    def __init__(self):
        self.sent: list[str] = []
        self.out = queue.Queue()
        self.stdin = self
        self.stdout = self._lines()

    def _lines(self):
        while True:
            line = self.out.get()
            if line is None:
                return
            yield line

    def write(self, text):
        self.sent.append(text.rstrip("\n"))

    def flush(self):
        pass

    def poll(self):
        return None

    def terminate(self):
        pass


class PriorityQueryTest(unittest.TestCase):
    def setUp(self):
        """A started StrataEngine's transport state over FakeProcess; `_pump` runs as it does for a real engine."""
        self.proc = FakeProcess()
        self.e = StrataEngine("missing-executable", [], lazy=True)
        self.e.proc, self.e.lines, self.e.slot_q = self.proc, queue.Queue(), []
        self.e.ended, self.e.batch, self.e.wlock = False, 0, threading.Lock()
        self.e.slot_cv = threading.Condition()
        self.e.wait_lens, self.e.waiting, self.e.ctl_epoch = [], 0, 0
        self.e.ctl = threading.Lock()
        self.e.gen = 1
        self.pump = threading.Thread(target=self.e._pump, daemon=True)
        self.pump.start()
        self.results = []

    def tearDown(self):
        self.proc.out.put(None)              # the engine's output closes: _pump publishes EOF and ends
        self.pump.join(2)

    def ask(self, ids, timeout=None):
        t = threading.Thread(target=lambda: self.results.append(self.e.priority_query(ids, timeout)))
        t.start()
        return t

    def until(self, cond, s=2.0):
        end = time.time() + s
        while time.time() < end and not cond():
            time.sleep(0.005)
        self.assertTrue(cond())

    def answer(self, cls):
        """The engine's answer to the last TIER line it was sent."""
        seq = self.proc.sent[-1].split()[1]
        self.proc.out.put(f"TIER {seq} {cls}\n")

    def test_the_query_is_one_line_of_512_token_probes(self):
        """A 1,200-token prompt asks at 512 and 1,024 tokens only; a 10,000-token one stops at 8,192."""
        ids = list(range(1200))
        t = self.ask(ids)
        self.until(lambda: self.proc.sent)
        f = self.proc.sent[0].split()
        self.assertEqual(f[:3], ["TIER", "0", "2"])
        self.assertEqual([int(x.split(":")[0]) for x in f[3:]], [512, 1024])
        self.assertEqual([int(x.split(":")[1], 16) for x in f[3:]],
                         [priority_token_hash(ids, 512), priority_token_hash(ids, 1024)])
        self.answer(2)                       # the engine's class: live
        t.join(2)
        self.assertEqual(self.results, [2])
        self.assertTrue(self.e.lines.empty(), "a TIER answer is never a request's data")

        self.proc.sent.clear()
        t = self.ask(list(range(10000)))
        self.until(lambda: self.proc.sent)
        f = self.proc.sent[0].split()
        self.assertEqual([int(x.split(":")[0]) for x in f[3:]], list(range(512, 8193, 512)))
        self.answer(0)
        t.join(2)
        self.assertEqual(self.results, [2, 0])

    def test_a_short_prompt_is_not_queried(self):
        """Under one probe there is no conversation to recognise: class 0, no engine line."""
        self.assertEqual(self.e.priority_query([1, 2, 3]), 0)
        self.assertEqual(self.proc.sent, [])

    def test_a_timeout_leaves_the_request_unclassified_and_drops_a_late_answer(self):
        t = self.ask(list(range(600)), timeout=0.05)
        t.join(2)
        self.assertEqual(self.results, [None])
        self.assertEqual(self.e.priority_waiters, {})
        self.answer(2)                       # too late: nothing waits for that sequence any more
        time.sleep(0.05)
        self.assertEqual(self.e.priority_waiters, {})
        self.assertEqual(self.results, [None])

    def test_start_returns_at_once_and_a_late_answer_upgrades_the_waiting_entry(self):
        """The request queues class 0 immediately; the answer, a chunk later, raises its entry under slot_cv."""
        t0 = time.monotonic()
        w = self.e.priority_query_start(list(range(600)))
        self.assertIsNotNone(w)
        self.assertLess(time.monotonic() - t0, 0.05, "the query must not wait for the answer")
        self.assertIsNone(w["class"])
        self.assertTrue(self.e.ctl.acquire(timeout=1))
        cancel = threading.Event()
        got = []
        t = threading.Thread(target=lambda: got.append(consume(self.e._take_control(cancel, 600, new=True, waiter=w))))
        t.start()
        self.until(lambda: w["entry"] is not None)
        self.assertEqual(w["entry"][3], 0)
        self.answer(2)                       # the engine answers between two chunks of the read
        self.until(lambda: w["entry"] is not None and w["entry"][3] == 2)
        self.e.ctl.release()
        t.join(2)
        self.assertEqual(got, [True])
        self.assertIsNone(w["entry"], "the entry is detached when the wait ends")
        self.e.priority_forget(w)
        self.assertNotIn(w["seq"], self.e.priority_waiters)

    def test_a_late_answer_after_the_request_ended_touches_nothing(self):
        w = self.e.priority_query_start(list(range(600)))
        self.assertIsNotNone(w)
        entry = [600, time.monotonic(), True, 0]
        w["entry"] = entry                   # as if the wait had registered it
        self.e.priority_forget(w)            # the request ended before the engine answered
        self.assertNotIn(w["seq"], self.e.priority_waiters)
        self.answer(2)
        time.sleep(0.05)
        self.assertEqual(entry[3], 0, "a forgotten waiter's entry is never touched")
        self.assertIsNone(w["class"])
        self.assertFalse(w["event"].is_set())

    def test_a_dead_engine_has_no_class(self):
        self.e.ended = True
        self.assertIsNone(self.e.priority_query(list(range(600))))
        self.assertEqual(self.proc.sent, [])


class _RecordingEngine(MockEngine):
    """A mock engine that answers the query without a process: `cls` is the class already in hand when it starts."""

    def __init__(self, tok, cls=None):
        super().__init__(tok, "hello")
        self.cls = cls
        self.starts, self.forgotten, self.sampling = [], [], None

    def priority_query_start(self, ids):
        self.starts.append(list(ids))
        return {"seq": len(self.starts), "event": threading.Event(), "class": self.cls, "entry": None}

    def priority_forget(self, waiter):
        self.forgotten.append(waiter)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class PriorityServiceTest(unittest.TestCase):
    def run_one(self, admit, cls=None, sampling=None):
        tok = ByteTokenizer()
        template = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        eng = _RecordingEngine(tok, cls)
        svc = Service(eng, tok, template)
        svc.priority_admit = admit
        for _ in svc.run([104, 105], False, None, 4, sampling or {}, threading.Event()):
            pass
        return eng

    def test_run_starts_the_query_without_waiting_and_drops_a_client_class(self):
        eng = self.run_one(True, cls=None, sampling={"strata_priority": 2})
        self.assertEqual(len(eng.starts), 1, "the query is started once, before the request queues")
        self.assertIn("strata_priority_waiter", eng.sampling)
        self.assertNotIn("strata_priority", eng.sampling, "a client-sent class never reaches the scheduler")
        self.assertEqual(len(eng.forgotten), 1, "the waiter is dropped when the request ends")
        self.assertIs(eng.sampling["strata_priority_waiter"], eng.forgotten[0])

        off = self.run_one(False, sampling={"strata_priority": 1})
        self.assertEqual(off.starts, [], "priority_admit off: no query is sent")
        self.assertNotIn("strata_priority", off.sampling)

    def test_an_answer_already_in_hand_is_the_initial_class(self):
        eng = self.run_one(True, cls=1)
        self.assertEqual(eng.sampling.get("strata_priority"), 1)


if __name__ == "__main__":
    unittest.main()
