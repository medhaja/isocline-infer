import queue
import threading
import unittest
from types import SimpleNamespace

from isocline_infer.server.idle_coalesce import collect, parse_ms, new_stats, record


class FakeQueue:
    def __init__(self, arrivals=()):
        self.now = 0.
        self.arrivals = list(arrivals)
        self.gets = []

    def clock(self):
        return self.now

    def get(self, timeout):
        self.gets.append(timeout)
        if self.arrivals and self.arrivals[0][0] <= self.now + timeout:
            self.now, item = self.arrivals.pop(0)
            return item
        self.now += timeout
        raise queue.Empty


def req(i, size=128, *, cancelled=False, expired=False):
    r = SimpleNamespace(request_id=i, prompt_tokens=[1]*size,
                        cancel_event=threading.Event(), expired=expired)
    if cancelled:
        r.cancel_event.set()
    return r


def admit(r, active):
    if not r.cancel_event.is_set() and not r.expired:
        active[r.request_id] = r


class CoalesceTests(unittest.TestCase):
    def call(self, q, active=None, **kwargs):
        active = {0:req(0)} if active is None else active
        opts = dict(was_idle=True, ms=5, max_requests=32, max_tokens=4096,
                    clock=q.clock)
        opts.update(kwargs)
        return collect(q, active, admit, threading.Event(), **opts)

    def test_parse(self):
        for s,n in (("0",0),("2.5",2.5),("20",20)):
            self.assertEqual(parse_ms(s),n)
        for s in ("nan","inf","-1","20.1","x",None):
            with self.assertRaises(ValueError):
                parse_ms(s)

    def test_disabled_control(self):
        q = FakeQueue([(0,req(1))])
        r = self.call(q, ms=0)
        self.assertEqual(r["initial"],1)
        self.assertEqual(r["additional"],0)
        self.assertEqual(r["waited_ms"],0)
        self.assertEqual(q.gets,[])

    def test_active_decode_never_waits(self):
        q = FakeQueue()
        self.assertIsNone(self.call(q,was_idle=False))
        self.assertEqual(q.gets,[])

    def test_empty_never_waits(self):
        q = FakeQueue()
        self.assertIsNone(self.call(q,active={}))
        self.assertEqual(q.gets,[])

    def test_hard_window(self):
        q = FakeQueue([(.001, req(1)),(.004, req(2)),(.006, req(3))])
        r = self.call(q)
        self.assertEqual(r["additional"],2)
        self.assertAlmostEqual(q.now,.005)
        self.assertAlmostEqual(r["waited_ms"],5)
        self.assertEqual(len(q.arrivals),1)

    def test_full_request_budget(self):
        q = FakeQueue([(.002,req(1))])
        r = self.call(q,max_requests=2)
        self.assertTrue(r["full"])
        self.assertEqual(r["additional"],1)
        self.assertAlmostEqual(r["waited_ms"],2)

    def test_full_token_budget(self):
        q = FakeQueue()
        r = self.call(q,max_tokens=128)
        self.assertTrue(r["full"])
        self.assertEqual(q.gets,[])

    def test_single_request_capacity(self):
        q = FakeQueue()
        self.assertTrue(self.call(q,max_requests=1)["full"])
        self.assertEqual(q.gets,[])

    def test_cancelled_not_counted(self):
        q = FakeQueue([(.001,req(1,cancelled=True)),(.002,req(2))])
        r = self.call(q,max_requests=2)
        self.assertEqual(r["additional"],1)
        self.assertAlmostEqual(r["waited_ms"],2)

    def test_expired_active_avoids_wait(self):
        q = FakeQueue()
        self.call(q,active={0:req(0,expired=True)})
        self.assertEqual(q.gets,[])

    def test_stop(self):
        q = FakeQueue()
        stop = threading.Event()
        stop.set()
        r = collect(q,{0:req(0)},admit,stop,was_idle=True,ms=5,
                    max_requests=32,max_tokens=4096,clock=q.clock)
        self.assertEqual(r["waited_ms"],0)
        self.assertEqual(q.gets,[])

    def test_counters(self):
        q = FakeQueue([(.001,req(1))])
        stats = new_stats(5)
        record(stats,self.call(q,max_requests=2))
        record(stats,self.call(FakeQueue(),ms=0))
        record(stats,None)
        self.assertEqual(stats["windows"],2)
        self.assertEqual(stats["first_batch_requests"],3)
        self.assertEqual(stats["additional_requests"],1)
        self.assertEqual(stats["full_windows"],1)
        self.assertAlmostEqual(stats["waited_ms"],1)


if __name__ == "__main__":
    unittest.main()
