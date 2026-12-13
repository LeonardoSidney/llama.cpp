import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
prefetch = importlib.import_module("moe-cache-prefetch")
sys.path.pop(0)


def run_trace(ids, slots=2):
    group = SimpleNamespace(layers=[0, 1], n_expert=4, expert_bytes=2**20)
    records = [(i % 2, 1, (e,), 1) for i, e in enumerate(ids)]
    rows = prefetch.simulate([(group, slots, records)], window=4, minimum=2)
    return {(r["policy"], r["threshold"]): r for r in rows}


class TestPrefetch(unittest.TestCase):
    def test_capacity_cost(self):
        rows = run_trace([0, 1] * 4)
        self.assertEqual(rows["last", 0]["useful"], 3)
        for policy in ("recent", "cross"):
            r = rows[policy, 1]
            self.assertEqual((r["issued"], r["useful"]), (2, 2))
            self.assertEqual((r["baseline"], r["reserved"]), (2, 8))
            self.assertEqual((r["best_case_saved"], r["extra_mib"]), (-4, 6))

    def test_no_future_routing(self):
        rows = run_trace([0, 1, 0, 1, 0, 2])
        r = rows["cross", 1]
        self.assertEqual((r["issued"], r["wasted"]), (1, 1))
        self.assertEqual(r["extra_mib"], r["added_misses"] - r["removed_misses"] + 1)
        self.assertEqual(run_trace([0, 1])["cross", 0]["issued"], 0)

    def test_resident(self):
        for r in run_trace([0, 1] * 4, slots=3).values():
            self.assertEqual(r["issued"], 0)
            self.assertIsNone(r["precision_pct"])

    def test_conditioning_and_expiration(self):
        pred = prefetch.Predictor(3, 1)
        pred.observe(1, (0,), (2,))
        pred.observe(1, (1,), (3,))
        pred.observe(1, (1,), (3,))
        slots = [2] * 4
        choices = pred.predict(1, (0,), slots, 2)
        self.assertEqual(choices["cross"], (2, 1))
        self.assertEqual(choices["recent"], (3, 2 / 3))
        pred.observe(1, (1,), (3,))
        slots[3] = 0
        self.assertEqual(pred.predict(1, (0,), slots, 2)["recent"], (None, 0))

    def test_batch_counts_once(self):
        group = SimpleNamespace(layers=[0, 1], n_expert=4, expert_bytes=2**20)
        records = [(0, 2, (0, 1, 0, 1), 2), (1, 2, (2, 3, 2, 3), 2)]
        rows = list(prefetch.simulate([(group, 5, records * 2)]))
        self.assertEqual(rows[0]["baseline"], 4)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            list(prefetch.simulate([(group, 4, records)]))

    def test_invalid_trace(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run_trace([1])
        with self.assertRaisesRegex(ValueError, "insufficient"):
            run_trace([1, 2], slots=1)
        group = SimpleNamespace(layers=[0, 1], n_expert=4)
        with self.assertRaisesRegex(ValueError, "unexpected layer"):
            list(prefetch.simulate([(group, 3, [(1, 1, (0,), 1)])]))


if __name__ == "__main__":
    unittest.main()
