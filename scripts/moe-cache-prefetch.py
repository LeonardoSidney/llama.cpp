#!/usr/bin/env python3
"""Causal next-layer prefetch replay for a single group of consecutive MoE layers."""

import argparse
import csv
import importlib
import struct
from collections import Counter, defaultdict, deque
from pathlib import Path

replay = importlib.import_module("moe-cache-replay")
POLICIES = ("last", "recent", "cross")
THRESHOLDS = (0, 0.25, 0.5, 0.75, 0.9, 1)


class History:
    """Count visits containing each expert, not repetitions within one visit."""

    def __init__(self, window):
        self.visits = deque(maxlen=window)
        self.counts = Counter()

    def add(self, experts):
        if len(self.visits) == self.visits.maxlen:
            for e in self.visits.popleft():
                self.counts[e] -= 1
                if not self.counts[e]:
                    del self.counts[e]
        self.visits.append(experts)
        self.counts.update(experts)

    def candidate(self, slots, capacity, minimum):
        if len(self.visits) < minimum:
            return None, 0
        best, count = None, 0
        for e, n in self.counts.items():
            if n > count and slots[e] >= capacity:
                best, count = e, n
        return best, count / len(self.visits)


class Predictor:
    def __init__(self, window, minimum):
        self.minimum = minimum
        self.last = {}
        self.recent = defaultdict(lambda: History(window))
        self.cross = defaultdict(lambda: History(window))

    def predict(self, target, source, slots, capacity):
        # The target layer's routing is still unknown. Ties follow observation order.
        last = next((e for e in self.last.get(target, ()) if slots[e] >= capacity), None)
        recent = self.recent[target].candidate(slots, capacity, self.minimum)
        cross = max((self.cross[target, e].candidate(slots, capacity, self.minimum) for e in source),
                    key=lambda pair: pair[1])
        return {"last": (last, 1), "recent": recent, "cross": cross}

    def observe(self, layer, source, experts):
        self.last[layer] = experts
        self.recent[layer].add(experts)
        for e in source:
            self.cross[layer, e].add(experts)


def demand(cache, layer, ids, used, experts):
    slots = cache.slot_map[layer]
    misses = {e for e in experts if slots[e] >= cache.n_slots}
    cache.lookup(layer, ids, used, len(experts))
    return misses


def simulate(groups, window=32, minimum=4):
    if len(groups) != 1:
        raise ValueError("expected one cache group")
    g, slots, records = groups[0]
    layers = sorted(g.layers)
    if len(layers) < 2 or layers != list(range(layers[0], layers[-1] + 1)):
        raise ValueError("expected consecutive cached layers")
    if slots < 2 or any(min(len(ids), g.n_expert) >= slots for _, _, ids, _ in records):
        raise ValueError("insufficient slots to reserve one for prefetch")

    base = replay.Policy(g, slots, "class_lru")
    # One scratch slot is exchanged with the demand victim on a hit. The normal
    # replacement policy sees the same demand stream regardless of speculation.
    cache = replay.Policy(g, slots - 1, "class_lru")
    predictor = Predictor(window, minimum)
    outcomes = defaultdict(Counter)
    baseline = reserved = added = removed = 0
    source = ()
    pending = {}
    for i, (layer, used, ids, _) in enumerate(records):
        if layer != layers[i % len(layers)]:
            raise ValueError(f"unexpected layer {layer} at record {i}")
        experts = tuple(dict.fromkeys(ids))
        original = demand(base, layer, ids, used, experts)
        misses = demand(cache, layer, ids, used, experts)
        baseline += len(original)
        reserved += len(misses)
        added += len(misses - original)
        removed += len(original - misses)
        for policy, (expert, score) in pending.items():
            if expert is not None:
                outcomes[policy][score, expert in misses] += 1
        predictor.observe(layer, source, experts)

        if layer == layers[-1]:
            pending = {}
            source = ()
        else:
            # Use the first routed ID of each source token as a context key.
            source = tuple(dict.fromkeys(ids[::used]))
            pending = predictor.predict(layer + 1, source, cache.slot_map[layer + 1], cache.n_slots)
    if pending:
        raise ValueError("incomplete final layer pass")

    for policy in POLICIES:
        for threshold in ((0,) if policy == "last" else THRESHOLDS):
            issued = useful = 0
            for (score, hit), count in outcomes[policy].items():
                if score >= threshold:
                    issued += count
                    if hit:
                        useful += count
            wasted = issued - useful
            exposed = reserved - useful
            yield dict(policy=policy, threshold=threshold, slots=slots, baseline=baseline, reserved=reserved,
                       added_misses=added, removed_misses=removed, issued=issued, useful=useful, wasted=wasted,
                       precision_pct=round(100 * useful / issued, 4) if issued else None,
                       best_case_exposed=exposed, best_case_saved=baseline - exposed,
                       extra_mib=(reserved + wasted - baseline) * g.expert_bytes / 2**20)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mib", required=True, type=int, help="cache budget at capture, CPU share must be zero")
    ap.add_argument("--check-logs", action="store_true", help="check ClassLRU against sibling .log files")
    ap.add_argument("--window", type=int, default=32, help="recent visits per layer or context")
    ap.add_argument("--minimum", type=int, default=4, help="minimum visits before scoring")
    args = ap.parse_args()
    if not 1 <= args.minimum <= args.window or args.mib < 1:
        ap.error("require 1 <= minimum <= window and a positive cache size")
    if len({p.name for p in args.traces}) != len(args.traces):
        ap.error("trace filenames must be unique")
    inputs = args.traces + [p.with_suffix(".log") for p in args.traces]
    if args.out.resolve() in {p.resolve() for p in inputs}:
        ap.error("output cannot overwrite a trace or log")
    rows = []
    for path in args.traces:
        groups = replay.checked_trace(path, args)
        for row in simulate(groups, args.window, args.minimum):
            rows.append(dict(trace=path.name, window=args.window, minimum=args.minimum, **row))
        print(f"{path.name}: {row['baseline']} misses, {row['reserved']} with one slot reserved")
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, struct.error) as exc:
        raise SystemExit(str(exc))
