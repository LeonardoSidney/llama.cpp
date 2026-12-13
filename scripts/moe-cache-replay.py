#!/usr/bin/env python3
"""Compare zero-CPU-share MoE cache policies on independent MCT1 traces."""

import argparse
import csv
import heapq
import importlib
import itertools
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

tune = importlib.import_module("moe-cache-tune")


class Policy(tune.ClassLRU):
    def __init__(self, group, slots, params):
        if params == "lru":
            self.N_CLASS = 1
        super().__init__(group.layers, group.n_expert, slots)
        self.warmup = {}
        if params == "adaptive":
            self.warmup = {il: 10 * group.n_expert for il in group.layers}
        elif isinstance(params, tuple):
            self.configure(*params)

    def configure(self, half_life, exponent, bias):
        self.CRF_HALF_LIFE = half_life
        self.age_weights = [2.0 ** (-exponent * c) for c in range(self.N_CLASS)]
        self.class_bias = bias

    def lookup(self, il, ids, used, unique):
        if self.warmup:
            if self.warmup[il] > 0:
                self.configure(256, 0.5, 0.75)
            else:
                self.configure(128, 1, 0)
        misses, _ = self.plan(il, ids, used, 0, lambda _: 0)
        if self.warmup:
            self.warmup[il] -= unique - misses
        return misses


def oracle(records, slots):
    """Belady's MIN for equal-sized slots. Pin every expert in the current batch."""
    future = {}
    batches = []
    for i in reversed(range(len(records))):
        il, _, ids, _ = records[i]
        batch = {}
        for e in ids:
            key = il, e
            if key not in batch:
                batch[key] = future.get(key, len(records))
                future[key] = i
        batches.append(batch)

    resident = {}
    heap = []
    for batch in reversed(batches):
        misses = len(batch.keys() - resident.keys())
        if len(batch) > slots:
            raise ValueError("batch does not fit in cache")
        # Update next uses after eviction so references to pinned keys can be skipped.
        while len(resident) + misses > slots:
            neg, key = heapq.heappop(heap)
            if key not in batch and resident.get(key) == -neg:
                del resident[key]
        resident.update(batch)
        for key, nxt in batch.items():
            heapq.heappush(heap, (-nxt, key))
        yield misses


def prepare(path, mib):
    _, used, groups, records = tune.read_trace(path)
    by_layer = {il: g for g in groups for il in g.layers}
    if used <= 0 or any(not g.alignment or not g.dev_host_bytes or g.split_sum <= 0 or
                        not g.expert_bytes or g.n_expert <= 0 for g in groups):
        raise ValueError(f"{path}: invalid group metadata")
    if not records:
        raise ValueError(f"{path}: empty trace")
    batches = {g: [] for g in groups}
    for il, n, ids in records:
        g = by_layer.get(il)
        if not g or n <= 0 or not ids or len(ids) % n or min(ids) < 0 or max(ids) >= g.n_expert:
            raise ValueError(f"{path}: invalid record for layer {il}")
        batches[g].append((il, n, ids, len(set(ids))))
    result = []
    for g, batch in batches.items():
        if not batch:
            continue
        slots = tune.n_slots_of(g, mib, 0, used)
        if any(min(len(ids), g.n_expert) > slots for _, _, ids, _ in batch):
            raise ValueError(f"{path}: insufficient slots to replay the same lookups")
        result.append((g, slots, batch))
    return result


def simulate(groups, policy):
    accesses = misses = uploaded = cold = 0
    for group, slots, records in groups:
        seen = set()
        if policy == "oracle":
            counts = oracle(records, slots)
        else:
            cache = Policy(group, slots, policy)
        for il, n, ids, unique in records:
            count = next(counts) if policy == "oracle" else cache.lookup(il, ids, n, unique)
            accesses += unique
            misses += count
            uploaded += count * group.expert_bytes
            seen.update((il, e) for e in ids)
        cold += len(seen)
    return dict(hits=accesses - misses, misses=misses, cold=cold, reloads=misses - cold,
                hit_pct=round(100 * (1 - misses / accesses), 4), upload_mib=uploaded / 2**20)


def init_worker(groups):
    global training
    training = groups


def score(params):
    return simulate(training, params)["upload_mib"]


def sweep(traces, jobs, path):
    grid = list(itertools.product((8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024),
                                  (0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2), (0, 0.25, 0.5, 0.75)))
    scores = {}
    for name, groups in traces:
        if jobs == 1:
            scores[name] = [simulate(groups, params)["upload_mib"] for params in grid]
        else:
            with ProcessPoolExecutor(jobs, initializer=init_worker, initargs=(groups,)) as pool:
                scores[name] = list(pool.map(score, grid))
    return rank(grid, scores, path)


def rank(grid, scores, path):
    """Maximize the worst relative saving, then the total MiB saved."""
    baseline = grid.index((128, 1, 0))
    ranked = []
    for i, params in enumerate(grid):
        savings = [v[baseline] - v[i] for v in scores.values()]
        worst = min(delta / v[baseline] for delta, v in zip(savings, scores.values()))
        ranked.append((worst * 100, sum(savings), params, savings))
    ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["half_life", "exponent", "bias", *(name + "_saved_mib" for name in scores),
                         "worst_pct", "total_saved_mib"])
        for worst, total, params, savings in ranked:
            writer.writerow([*params, *savings, worst, total])
    return ranked[0][2]


def checked_trace(path, args):
    groups = prepare(path, args.mib)
    if args.check_logs:
        base = simulate(groups, "class_lru")
        expected = tune.cache_stats(path.with_suffix(".log").read_text())
        # The server rounds each of its two batch counters to 0.01 MiB.
        if (expected["cpu"] or abs(expected["up_mib"] - base["upload_mib"]) > 0.010001 or
                (expected["hits"], expected["misses"]) != (base["hits"], base["misses"])):
            raise ValueError(f"{path}: ClassLRU mismatch: server {expected}, replay {base}")
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", nargs="+", type=Path, help="independent MCT1 files, training traces first")
    ap.add_argument("--mib", type=int, required=True, help="cache budget used for capture")
    ap.add_argument("--check-logs", action="store_true", help="verify baseline against sibling .log files")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--sweep", type=Path, help="write 384 training scores to this CSV")
    selection.add_argument("--candidate", nargs=3, type=float, metavar=("HALF_LIFE", "EXPONENT", "BIAS"),
                           help="evaluate fixed ClassLRU parameters without tuning")
    ap.add_argument("--train", type=int, default=1, help="number of leading traces to tune on with --sweep")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.jobs < 1 or args.mib < 1:
        ap.error("jobs and mib must be positive")
    inputs = {p.resolve() for p in args.traces}
    if args.check_logs:
        inputs.update(p.with_suffix(".log").resolve() for p in args.traces)
    outputs = [p.resolve() for p in (args.out, args.sweep) if p]
    if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
        ap.error("use distinct input and output paths")
    if len({p.name for p in args.traces}) != len(args.traces):
        ap.error("trace filenames must be unique")
    if not 1 <= args.train <= len(args.traces) or (not args.sweep and args.train != 1):
        ap.error("--train must select a nonempty prefix of the traces for --sweep")
    policies = ["class_lru", "lru", "adaptive", "oracle"]
    if args.candidate:
        half_life, exponent, bias = args.candidate
        if not (1 <= half_life <= 65536 and 0 <= exponent <= 8 and 0 <= bias < 1):
            ap.error("expected half-life in [1,65536], exponent in [0,8] and bias in [0,1)")
        policies.append(tuple(args.candidate))
    if args.sweep:
        training_traces = ((p.name, checked_trace(p, args)) for p in args.traces[:args.train])
        policies.append(sweep(training_traces, args.jobs, args.sweep))
    rows = []
    for path in args.traces:
        groups = checked_trace(path, args)
        base = simulate(groups, "class_lru")
        for policy in policies:
            stats = base if policy == "class_lru" else simulate(groups, policy)
            delta = base["upload_mib"] - stats["upload_mib"]
            label = str(policy) if isinstance(policy, str) else "tuned" + str(policy)
            rows.append(dict(trace=path.name, policy=label, **stats, saved_mib=delta))
            print(f"{path.name} {label:22} {stats['hit_pct']:7.3f}% {stats['misses']:7} misses {delta:+10.2f} MiB saved")
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, struct.error) as exc:
        raise SystemExit(str(exc))
