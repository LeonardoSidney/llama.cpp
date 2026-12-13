import importlib
import itertools
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
replay = importlib.import_module("moe-cache-replay")
sys.path.pop(0)


def records(batches):
    return [(0, len(ids), ids, len(set(ids))) for ids in batches]


def optimum(batches, capacity):
    # Exhaust all legal eviction choices, including batches that pin multiple slots.
    costs = {frozenset(): 0}
    for ids in batches:
        selected = frozenset(ids)
        updated = {}
        for current, cost in costs.items():
            remaining = current - selected
            keep = min(len(remaining), capacity - len(selected))
            for retained in itertools.combinations(remaining, keep):
                state = selected.union(retained)
                total = cost + len(selected - current)
                updated[state] = min(total, updated.get(state, total))
        costs = updated
    return min(costs.values())


class ReplayTests(unittest.TestCase):
    def test_oracle_pins_whole_batch(self):
        for batches in itertools.product([(0,), (1,), (2,), (0, 1), (2, 0)], repeat=4):
            actual = sum(replay.oracle(records(batches), 2))
            self.assertEqual(actual, optimum(batches, 2), batches)

    def test_duplicate_ids_and_cold_start(self):
        g = SimpleNamespace(layers=[0], n_expert=3, expert_bytes=2**20)
        groups = [(g, 2, records([(0, 0), (1,), (0,), (2,), (1,)]))]
        for policy in ("class_lru", "lru", "adaptive", "oracle", (128, 1, 0)):
            stats = replay.simulate(groups, policy)
            self.assertEqual(stats["cold"], 3)
            self.assertEqual(stats["misses"] + stats["hits"], 5)
            self.assertEqual(stats["upload_mib"], stats["misses"])
        self.assertEqual(replay.simulate(groups, "lru")["reloads"], 1)
        self.assertEqual(replay.simulate(groups, "oracle")["reloads"], 0)

    def test_ranking_prefers_consistent_savings(self):
        grid = [(128, 1, 0), (256, 1, 0), (512, 1, 0)]
        scores = {"a": [100, 50, 95], "b": [100, 105, 95]}
        with tempfile.TemporaryDirectory() as tmp:
            best = replay.rank(grid, scores, Path(tmp) / "scores.csv")
            self.assertEqual(best, (512, 1, 0))

    def test_trace_and_server_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.mct"
            path.write_bytes(struct.pack("<4s7I2d3QIQ", b"MCT1", 1, 1, 1, 0, 3, 1, 0, 1, 1, 3 << 20, 3 << 20, 1, 1, 1 << 20)
                             + b"".join(struct.pack("<4i", 0, 1, 1, i) for i in [0, 1, 0, 2, 1]))
            args = SimpleNamespace(mib=3, check_logs=True)
            log = path.with_suffix(".log")
            log.write_text("llama_moe_cache: ubatch <= 8: hits = 1, misses = 4 (0 on the CPU), hit rate = 20.00%, uploaded = 4.00 MiB")
            groups = replay.checked_trace(path, args)
            self.assertEqual(groups[0][1], 2)
            self.assertEqual(replay.simulate(groups, (128, 1, 0)), replay.simulate(groups, "class_lru"))
            log.write_text("")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                replay.checked_trace(path, args)

    def test_separate_groups_and_layers(self):
        a = SimpleNamespace(layers=[0, 1], n_expert=2, expert_bytes=2**20)
        b = SimpleNamespace(layers=[2], n_expert=2, expert_bytes=2**21)
        groups = [(a, 1, [(i, 1, [0], 1) for i in (0, 1, 0)]), (b, 1, [(2, 1, [0], 1)])]
        for policy in ("class_lru", "oracle"):
            stats = replay.simulate(groups, policy)
            self.assertEqual((stats["cold"], stats["reloads"], stats["upload_mib"]), (3, 1, 5))


if __name__ == "__main__":
    unittest.main()
