"""Bonus · stage 5 (shard 6,000 parcels over N workers) rewritten with Ray local,
compared with the multiprocessing version in lab/s2/distdata.py (unchanged, FROZEN).

Run from the repo root:   .venv/bin/python submission/bonus/ray_shard.py
Writes results/bonus/ray_shard.json.

Same work per worker as distdata._worker: keep the parcels whose shard_of(shard_key(p), n) == rank,
then w2_checksum(len(p), blocks=1) for each. Same correctness report (once / duplicates / missing).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "bonus" / "ray_shard.json"
N, REPS = 4, 5

import ray  # noqa: E402

from lab.s2 import distdata  # noqa: E402


@ray.remote
def shard_worker(rank: int, n: int, ids: list[str]):
    from lab.s2.shard import shard_key, shard_of
    from lab.s2.workloads import w2_checksum
    t0 = time.perf_counter()
    mine = [p for p in ids if shard_of(shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    return rank, mine, time.perf_counter() - t0


def run_ray(n: int) -> dict:
    ids = distdata.parcels()
    t0 = time.perf_counter()
    ids_ref = ray.put(ids)                                   # one copy in the object store, shared by all tasks
    got = ray.get([shard_worker.remote(r, n, ids_ref) for r in range(n)])
    wall = time.perf_counter() - t0
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {r: len(m) for r, m, _ in got}
    return {"n": n, "processed_once": sum(1 for v in seen.values() if v == 1),
            "duplicates": sum(1 for v in seen.values() if v > 1), "missing": len(ids) - len(seen),
            "per_worker": counts, "wall_s": wall, "imbalance": max(counts.values()) / (len(ids) / n)}


def main() -> None:
    mp_runs = [distdata.run(N) for _ in range(REPS)]

    t0 = time.perf_counter()
    ray.init(num_cpus=N, include_dashboard=False, log_to_driver=False,
             runtime_env={"env_vars": {"PYTHONPATH": str(ROOT)}})
    init_s = time.perf_counter() - t0
    ray_runs = [run_ray(N) for _ in range(REPS)]              # first run includes starting Ray worker processes
    ray.shutdown()

    def summary(runs):
        w = [r["wall_s"] for r in runs]
        last = runs[-1]
        return {"wall_s_runs": w, "wall_s_first": w[0], "wall_s_median_warm": statistics.median(w[1:]),
                "processed_once": last["processed_once"], "duplicates": last["duplicates"],
                "missing": last["missing"], "imbalance": last["imbalance"], "per_worker": last["per_worker"]}

    out = {"n_workers": N, "reps": REPS,
           "multiprocessing_spawn": summary(mp_runs) | {"note": "lab/s2/distdata.run: new spawn processes every run"},
           "ray_local": summary(ray_runs) | {"ray_init_s": init_s,
                                            "note": "ray.init once; worker processes reused across runs"},
           "ray": ray.__version__, "python": sys.version.split()[0], "cpu_count": os.cpu_count(), "time": time.time()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for k in ("multiprocessing_spawn", "ray_local"):
        s = out[k]
        print(f"{k:22s} first {s['wall_s_first']:.3f}s  warm median {s['wall_s_median_warm']:.3f}s  "
              f"once {s['processed_once']} dup {s['duplicates']} miss {s['missing']} imbalance {s['imbalance']:.2f}")
    print(f"ray.init {init_s:.2f}s   wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
