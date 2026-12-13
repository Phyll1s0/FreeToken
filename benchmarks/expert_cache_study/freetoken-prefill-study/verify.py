"""Recompute the prefill study from anonymous per-repeat measurements."""

import argparse
import csv
import subprocess
import tempfile
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REV = "9e387af76e172919d4e45151490efc48e967c397"
SRC = "python/freetoken/moe/offload_cache.py"
RUNS = {
    ("comparison", 142): ["LRU", "frequent"],
    ("comparison", 8192): ["LRU", "frequent"],
    ("control", 142): ["LRU", "frequent", "uniform", "inverted"],
}


def check_patch(repository):
    """Use only local Git objects. Do not modify a checkout or its index."""
    source = subprocess.check_output(["git", "-C", repository, "show", REV + ":" + SRC])
    patch = ROOT / "pr676-age.patch"
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / SRC
        file.parent.mkdir(parents=True)
        file.write_bytes(source)
        for opts in (["--check"], [], ["--reverse"]):
            subprocess.run(["git", "apply", "--whitespace=error", *opts, str(patch)], cwd=tmp, check=True)
            if not opts:
                compile(file.read_bytes(), SRC, "exec")
                if (
                    sha256(file.read_bytes()).hexdigest()
                    != "218c98cd78d6cc5d74ad0f93376ce2ce97d416e754b221fc07bde56697129649"
                ):
                    raise ValueError("Unexpected patched source digest")
                if file.read_bytes().count(b"\n") - source.count(b"\n") != 13:
                    raise ValueError("The experimental change should add 13 lines")
        if file.read_bytes() != source:
            raise ValueError("Failed patch round trip")
    print(f"Patch applies cleanly, parses and reverses on {REV[:8]}.")


def measurements():
    samples = defaultdict(dict)
    positions = Counter()
    with (ROOT / "a6000.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            run, n, policy = r["run"], int(r["cutoff"]), r["policy"]
            group, rep, pos = map(int, (r["group"], r["repeat"], r["position"]))
            key = (run, n, policy, group)
            if policy not in RUNS[run, n] or not 1 <= group <= 12 or rep in samples[key]:
                raise ValueError(f"Invalid or duplicate observation {key} {rep}")
            positions[run, n, policy, rep, pos] += 1
            ttft, decode = float(r["ttft_sum_ms"]), float(r["decode_sum_ms"])
            first = float(r["first_request_ms"])
            row = (
                ttft + decode,
                ttft / 4,
                decode / 52,
                int(r["decode_misses"]),
                first,
                ttft + decode - first,
                float(r["http_sum_ms"]),
                int(r["streamed_chunks"]),
            )
            if not np.isfinite(row).all() or min(row[:7]) <= 0 or not 0 <= row[-1] <= 4:
                raise ValueError(f"Invalid measurement {key}")
            samples[key][rep] = row
    result = {}
    for (run, n), policies in RUNS.items():
        size = 6 if run == "comparison" else 4
        for policy in policies:
            for rep in range(1, 4):
                for pos in range(1, size + 1):
                    if positions[run, n, policy, rep, pos] != 12 // size:
                        raise ValueError("Unbalanced order")
            selected = []
            for group in range(1, 13):
                rows = samples[run, n, policy, group]
                if set(rows) != {1, 2, 3} or len({(v[3], v[-1]) for v in rows.values()}) != 1:
                    raise ValueError(f"Inconsistent repeats {run} {policy} {group}")
                selected.append(sorted(rows.values(), key=lambda v: v[0])[1])
            result[run, n, policy] = np.array(selected)
            if sum(v[-1] for v in selected) != (27 if n == 142 else 0):
                raise ValueError("Unexpected streaming count")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="Optional local FreeToken repository containing the PR commit")
    args = parser.parse_args()
    if args.repo:
        check_patch(args.repo)
    data = measurements()
    ids = np.random.default_rng(676).integers(0, 12, size=(6000, 12))
    for (run, n), policies in RUNS.items():
        print(f"\n{run}  N={n}   12 paired groups, three timed repeats each")
        print("policy      group_ms  TTFT_ms  TPOT_ms   misses   saved [95% paired CI]  wins")
        base = data[run, n, "LRU"]
        for policy in policies:
            x = data[run, n, policy]
            total, ttft, tpot, miss = x[:, :4].mean(axis=0)
            line = f"{policy:10s} {total:9.2f} {ttft:8.2f} {tpot:8.2f} {miss:8.2f}"
            if policy != "LRU":
                saved = 100 * (1 - x[:, 0].sum() / base[:, 0].sum())
                boot = 100 * (1 - x[ids, 0].sum(axis=1) / base[ids, 0].sum(axis=1))
                lo, hi = np.quantile(boot, [0.025, 0.975])
                wins = np.sum(x[:, 0] < base[:, 0])
                line += f" {saved:6.2f}% [{lo:5.2f}, {hi:5.2f}] {wins:3}/12"
            print(line)
        diff = 100 * (1 - data[run, n, "frequent"][:, :7].sum(axis=0) / base[:, :7].sum(axis=0))
        print(
            "Frequent vs LRU, saved   "
            + "   ".join(
                f"{k} {v:.2f}%"
                for k, v in zip(["TTFT", "TPOT", "misses", "first", "next 3", "HTTP"], diff[1:])
            )
        )


if __name__ == "__main__":
    main()
