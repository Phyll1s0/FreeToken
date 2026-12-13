"""Three synthetic routes for one shared pool. No model, GPU or external data needed."""

import csv
from pathlib import Path


def replay(slots, recycle, repeated_from=0):
    """Layers before repeated_from pick eight new experts at each step."""
    last = [0] * slots
    owner = [None] * slots
    misses = []
    for token in range(3):
        count = 0
        for layer in range(48):
            now = token * 48 + layer + 1
            start = token * 8 if layer < repeated_from else 0
            experts = [(layer, start + e) for e in range(8)]
            hits = [i for i, e in enumerate(owner) if e in experts]
            for i in hits:
                last[i] = now
            missing = [e for e in experts if e not in owner]
            victims = sorted(range(slots), key=lambda i: (last[i], i))[: len(missing)]
            for i, e in zip(victims, missing):
                owner[i], last[i] = e, now
            assert all(e in owner for e in experts)
            count += len(missing)
            if recycle and slots < 384 and layer >= slots // 8 - 1:
                for i in hits + victims:
                    last[i] = 0
        misses.append(count)
    return misses


if __name__ == "__main__":
    print("All layers repeat. Numbers are missed experts in three consecutive steps.")
    print("slots   LRU misses per step      recycle misses per step")
    for size in (256, 320, *range(376, 385)):
        print(f"{size:5}   {replay(size, False)!s:24} {replay(size, True)}")
    assert replay(376, False) == [384, 384, 384]
    assert replay(376, True) == [384, 16, 16]
    assert replay(384, True) == replay(384, False) == [384, 0, 0]
    for size in range(376, 385):
        assert replay(size, False) == [384] + [48 * (384 - size)] * 2
    print("No layers repeat at 376 slots:", replay(376, False, 48), replay(376, True, 48))
    assert replay(376, False, 48) == replay(376, True, 48) == [384, 384, 384]
    print("Only the final two layers repeat at 383 slots:", replay(383, False, 46), replay(383, True, 46))
    assert replay(383, False, 46) == [384, 370, 370]
    assert replay(383, True, 46) == [384, 384, 384]
    # The GPU reference comes from cache lookups only, without copying any weights.
    expected = {
        (s, p, k) for s in (256, 320, *range(376, 385)) for p in ("stock", "demote") for k in (0, 46, 48)
    }
    with (Path(__file__).parent / "data" / "synthetic.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = int(r["slots"]), r["policy"], int(r["changing_layers"])
            expected.remove(key)
            cpu = replay(key[0], key[1] == "demote", key[2])
            gpu = [int(r["misses_" + str(i)]) for i in (1, 2, 3)]
            if cpu != gpu:
                raise ValueError((key, cpu, gpu))
    if expected:
        raise ValueError("Incomplete GPU reference")
    print("All 66 CPU traces match the 4060 cache kernel.")
