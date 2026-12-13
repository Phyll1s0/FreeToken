"""Check the supplied measurements without loading a model. Python 3.10+ and NumPy."""

import argparse
import csv
import subprocess
import tempfile
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REVISION = "c6c6d25cafcfb707651eeaf9fe5d19f269a79496"
FILE = "python/freetoken/moe/offload_cache.py"


def table(filename):
    with (ROOT / "data" / filename).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def compare(title, x, y):
    """One observation per matched input, never one per token or repeated timing."""
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape and x.ndim == 1
    assert np.all(np.isfinite([x, y])) and np.all(x > 0) and np.all(y > 0)
    saved = 100 * (1 - y.sum() / x.sum())
    interval = ""
    if len(x) >= 12:
        draws = np.random.default_rng(676).integers(0, len(x), size=(6000, len(x)))
        diffs = 100 * (1 - y[draws].sum(1) / x[draws].sum(1))
        low, high = np.quantile(diffs, [0.025, 0.975])
        interval = f" [{low:.2f}, {high:.2f}]"
    print(
        f"{title:24s} {x.mean():8.3f} -> {y.mean():8.3f}  "
        f"saved {saved:6.2f}%{interval}  faster {sum(y < x)}/{len(x)}  "
        f"worst {(100 * (1 - y / x)).min():.2f}%"
    )


def transfers(current):
    print("Main snapshot" if current else "PR #676 snapshot")
    samples = defaultdict(list)
    positions = Counter()
    for r in table("transfer_main.csv" if current else "transfer.csv"):
        arm = r["policy"], int(r["slots"])
        assert int(r["round"]) == (1 if arm[1] in (376, 384) else 2)
        b, rep = int(r["group"]), int(r["repeat"])
        assert int(r["steps"]) == 4 and 1 <= b <= 12 and 1 <= rep <= 3
        positions[arm, rep, int(r["position"])] += 1
        values = [float(r[k]) / 4 for k in ("wall_ms", "cuda_ms", "misses")]
        samples[arm, b].append((rep, values))
    arms = {("stock", 384)} | {(p, s) for p in ("stock", "demote") for s in (256, 320, 376)}
    if current:
        arms.add(("demote", 384))
    assert len(samples) == 12 * len(arms)
    data = {}
    for arm in arms:
        count = 3 if arm[1] >= 376 and not current else 4
        for rep in (1, 2, 3):
            for pos in range(1, count + 1):
                assert positions[arm, rep, pos] == 12 // count
        blocks = []
        for group in range(1, 13):
            s = samples[arm, group]
            assert sorted(k for k, _ in s) == [1, 2, 3]
            assert len({x[2] for _, x in s}) == 1
            # Select the entire observation at median CUDA time for all metrics.
            blocks.append(sorted((v for _, v in s), key=lambda v: v[1])[1])
        data[arm] = np.asarray(blocks)
    for n in (256, 320, 376, 384) if current else (256, 320, 376):
        for j, unit in enumerate(("wall ms/step", "CUDA ms/step", "misses/step")):
            compare(f"{n} {unit}", data["stock", n][:, j], data["demote", n][:, j])
    if current:
        assert np.array_equal(data["stock", 384][:, 2], data["demote", 384][:, 2])
    compare("376 stock / 384 stock", data["stock", 376][:, 0], data["stock", 384][:, 0])


def misses():
    d = {}
    for r in table("misses.csv"):
        key = int(r["slots"]), r["policy"], int(r["offset"]), int(r["group"])
        assert key not in d
        d[key] = (int(r["first4"]), int(r["later48"]))
        assert 0 <= d[key][0] <= 1536 and 0 <= d[key][1] <= 18432
    assert len(d) == 444
    print("slots    warm hit rate (LRU / demote)    misses per group (LRU / frequency / demote)")

    def samples(size, policy, offset=0):
        return np.array([d[size, policy, offset, i] for i in range(1, 13)])

    for n in sorted({s for s, _, _, _ in d}):
        a, b, c = samples(n, "stock"), samples(n, "stamp"), samples(n, "demote")
        if n >= 384:
            assert np.array_equal(a, c)
        aa, cc = (100 * (1 - m[:, 1].mean() / 18432) for m in (a, c))
        line = " / ".join(f"{x.sum(1).mean():8.2f}" for x in (a, b, c))
        print(f"{n:5}            {aa:5.2f}% / {cc:5.2f}%               {line}")
        if n in (256, 320, 376, 380, 383):
            intervals = [100 * (1 - samples(n, "demote", j).sum() / a.sum()) for j in (0, 16, 32)]
            print(
                f"        Rotating the affected layers saves {min(intervals):.2f}% to {max(intervals):.2f}% of decode misses."
            )


def service():
    """Compare two builds at identical capacity and report the cost of adding 8 rows."""
    records = table("bench.csv")
    runs = sorted({int(row["run"]) for row in records})
    assert runs and runs == list(range(1, len(runs) + 1))
    assert len(records) == len(runs) * 24
    gsm = {}
    for r in records:
        run, group, policy = int(r["run"]), int(r["group"]), r["policy"]
        key = (run, group, policy)
        assert key not in gsm and int(r["generated"]) == 32 and int(r["prefix"]) == 0
        assert int(r["replay_equal"]) == 1, "Stream replay output changed"
        ttft, tpot, latency, rate = (
            float(r[k]) for k in ("ttft_ms", "tpot_ms", "latency_ms", "decode_tok_s")
        )
        assert np.isclose(ttft + 31 * tpot, latency, rtol=1e-8)
        gsm[key] = (ttft, tpot, latency, rate, int(r["prompt"]))
    groups = range(1, 13)
    for n in runs:
        x, y = (np.asarray([gsm[n, g, a] for g in groups]) for a in ("main", "demote"))
        assert np.array_equal(x[:, -1], y[:, -1]) and x[:, -1].sum() == 931
    for j, metric in enumerate(("TTFT", "TPOT", "latency")):
        x, y = (
            np.mean([[gsm[n, g, a][j] for g in groups] for n in runs], axis=0) for a in ("main", "demote")
        )
        compare(f"GSM8K {metric} ms", x, y)
    for a in ("main", "demote"):
        print(f"GSM8K {a} decode tok/s {np.mean([gsm[n, g, a][3] for n in runs for g in groups]):.4f}")

    chats = table("chats.csv")
    assert len(chats) == len(runs) * (18 + 36) * 4 * 2
    samples, assignment, lengths = {}, {}, {}
    for r in chats:
        n, ph = int(r["run"]), r["phase"]
        c, g, t = (int(r[k]) for k in ("slots", "group", "request"))
        pos = int(r["position"])
        assert assignment.setdefault((n, ph, pos), (c, g)) == (c, g)
        key = n, ph, c, g, r["policy"], t
        assert key not in samples and int(r["equal_main"]) == 1, "Chat output changed"
        assert int(r["generated"]) == (16 if t <= 2 else 12)
        repeated = ph == "warm" and (c == 376 or g <= 3)
        assert int(r["equal_first"]) == (1 if repeated else -1)
        dimensions = int(r["prompt"]), int(r["prefix"])
        assert lengths.setdefault((g, t), dimensions) == dimensions
        vals = [float(r[k]) for k in ("ttft_est_ms", "decode_ms", "wall_ms", "prompt", "prefix")]
        assert 0 < float(r["prefill_ms"]) <= vals[0] and min(vals[:4]) > 0 and vals[4] >= 0
        samples[key] = vals
    for n in runs:
        for ph in ("first", "warm"):
            k = 18 if ph == "first" else 36
            assert len({assignment[n, ph, i] for i in range(1, k + 1)}) == k
        positions = Counter((assignment[n, "warm", i][0], (i - 1) % 3) for i in range(1, 37))
        assert len(positions) == 9 and all(x == 4 for x in positions.values())
        orders = Counter()
        for i in range(1, 37, 3):
            triple = [assignment[n, "warm", i + j] for j in range(3)]
            assert len({g for _, g in triple}) == 1
            orders[tuple(c for c, _ in triple)] += 1
        assert len(orders) == 6 and set(orders.values()) == {2}

    def stats(c, arm, ph):
        data = []
        for n in runs:
            blocks = []
            for g in groups:
                if ph == "first" and c != 376 and g > 3:
                    continue
                ttft, dec, wall, prompt, prefix = np.array(
                    [samples[n, ph, c, g, arm, i] for i in (1, 2, 3, 4)]
                ).T
                blocks.append(
                    [ttft.mean(), dec.sum() / 52, ttft.sum() + dec.sum(), wall.sum(), *prompt, *prefix]
                )
            data.append(blocks)
        return np.mean(data, axis=0)

    for ph in ("first", "warm"):
        for c in (320, 376, 384):
            x, y = (stats(c, a, ph) for a in ("main", "demote"))
            assert np.array_equal(x[:, 4:], y[:, 4:])
            for j, metric in enumerate(("TTFT est.", "TPOT", "service", "wall")):
                compare(f"{ph} {c} {metric} ms", x[:, j], y[:, j])
    x, y = (stats(c, "main", "warm") for c in (376, 384))
    assert np.array_equal(x[:, 4:], y[:, 4:])
    for j, metric in enumerate(("TTFT est.", "TPOT", "service", "wall")):
        compare(f"extra 72 MiB {metric}", x[:, j], y[:, j])


def diagnostic():
    """Separate reverse-order run with the native hit-rate log enabled each step."""
    rows = table("diagnostic.csv")
    d = {}
    assert len(rows) == 36
    for r in rows:
        s, g = int(r["slots"]), int(r["group"])
        key = s, g, r["policy"]
        assert key not in d and int(r["steps"]) == 32 and int(r["lookups"]) == 32 * 384
        assert int(r["equal_main"]) == 1 and 0 <= int(r["hits"]) <= 32 * 384
        x = [float(r[k]) for k in ("hits", "ttft_est_ms", "tpot_ms", "service_ms", "wall_ms")]
        assert np.isclose(x[1] * 4 + x[2] * 52, x[3]) and min(x[1:]) > 0
        d[key] = x
    for s in (320, 376, 384):
        groups = range(1, 13) if s == 376 else range(1, 4)
        x, y = (np.array([d[s, i, k] for i in groups]) for k in ("main", "demote"))
        if s == 384:
            assert np.array_equal(x[:, 0], y[:, 0])
        print(
            f"diagnostic {s} hits in final 8 steps "
            f"{100 * x[:, 0].mean() / 12288:.3f}% -> {100 * y[:, 0].mean() / 12288:.3f}%"
        )
        for j, name in ((2, "TPOT"), (4, "wall")):
            compare(f"diagnostic {s} {name} ms", x[:, j], y[:, j])


def capacity_scan():
    """Instrumented cold requests. Report 8 separate inputs per capacity."""
    rows = table("capacity.csv")
    samples, order = {}, {}
    for r in rows:
        s, g, pos = (int(r[k]) for k in ("slots", "group", "position"))
        a = r["policy"]
        assert int(r["equal_main"]) == 1 and int(r["lookups"]) == 3072
        assert (s, g, a) not in samples and order.setdefault((s, g), pos) == pos
        assert 0 <= int(r["hits"]) <= 3072
        assert min(float(r[k]) for k in ("tpot_ms", "ttft_est_ms", "wall_ms")) > 0
        samples[s, g, a] = [int(r["hits"]), float(r["tpot_ms"])]
    assert len(samples) == 128 and len(order) == 64
    ns = (256, 320, 376, 377, 378, 380, 383, 384)
    for g in range(1, 9):
        assert sorted(order[s, g] for s in ns) == list(range(1, 9))
    for s in ns:
        assert sorted(order[s, g] for g in range(1, 9)) == list(range(1, 9))
        x, y = (np.array([samples[s, g, a] for g in range(1, 9)]) for a in ("main", "demote"))
        if s == 384:
            assert np.array_equal(x[:, 0], y[:, 0])
        if s <= 376:
            assert not np.any(x[:, 0])
        print(
            f"sweep {s}: final 8-step hits {100 * x[:, 0].mean() / 3072:.2f}% -> {100 * y[:, 0].mean() / 3072:.2f}%"
        )
        compare(f"sweep {s} TPOT ms", x[:, 1], y[:, 1])


def check_source(repo):
    """Apply and undo in a temporary directory, leaving Git state untouched."""
    data = subprocess.check_output(["git", "-C", repo, "show", REVISION + ":" + FILE])
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / FILE
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        for opt in (["--check"], [], ["--reverse"]):
            subprocess.run(
                ["git", "apply", "--whitespace=error", *opt, str(ROOT / "decode.patch")],
                cwd=tmp,
                check=True,
            )
            if not opt:
                now = target.read_bytes()
                compile(now, FILE, "exec")
                assert (
                    sha256(now).hexdigest()
                    == "e13e2d11ec9fb7bbf761731b613c5163348057de6cc360e653a71eef92c29356"
                )
        assert target.read_bytes() == data
    print("Source and patch checked against the measured revision.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the data checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="local FreeToken repository with the pinned commit")
    args = parser.parse_args()
    if args.repo:
        check_source(args.repo)
    transfers(False)
    transfers(True)
    misses()
    service()
    diagnostic()
    capacity_scan()
