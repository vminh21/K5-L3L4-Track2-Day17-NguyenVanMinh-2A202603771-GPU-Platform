"""Bonus · torch.distributed (gloo, CPU) all-reduce vs the ring formula 2(N-1)/N * S / B.

Run from the repo root:   .venv/bin/python submission/bonus/gloo_allreduce.py
Writes results/bonus/gloo_allreduce.json.

1. Measure B: point-to-point bandwidth between 2 gloo processes (send/recv of a large tensor).
2. For N in {2, 3, 4} and several message sizes S, time all_reduce (median of REPS after warm-up).
3. Compare with the ring all-reduce model T = 2(N-1)/N * S / B.
"""
from __future__ import annotations

import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "bonus" / "gloo_allreduce.json"
SIZES_MB = [1, 4, 16, 64]
WORLD_SIZES = [2, 3, 4]
REPS, WARMUP = 10, 3
P2P_MB = 64


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)


def _p2p(rank: int, world: int, port: int, q) -> None:
    _init(rank, world, port)
    x = torch.ones(P2P_MB * 2**20 // 4, dtype=torch.float32)
    times = []
    for i in range(WARMUP + REPS):
        dist.barrier()
        t0 = time.perf_counter()
        if rank == 0:
            dist.send(x, dst=1)
            dist.recv(x, src=1)        # wait for the echo so rank 0 times a full round trip
        else:
            dist.recv(x, src=0)
            dist.send(x, dst=0)
        dt = time.perf_counter() - t0
        if i >= WARMUP:
            times.append(dt / 2)       # one direction
    if rank == 0:
        q.put(statistics.median(times))
    dist.destroy_process_group()


def _allreduce(rank: int, world: int, port: int, q) -> None:
    _init(rank, world, port)
    res = {}
    for mb in SIZES_MB:
        x = torch.ones(mb * 2**20 // 4, dtype=torch.float32)
        times = []
        for i in range(WARMUP + REPS):
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            dt = time.perf_counter() - t0
            if i >= WARMUP:
                times.append(dt)
        t = torch.tensor([statistics.median(times)])
        dist.all_reduce(t, op=dist.ReduceOp.MAX)   # the slowest rank defines completion
        res[mb] = float(t)
        assert torch.allclose(x[:4], torch.full((4,), float(world) ** (WARMUP + REPS)))
    if rank == 0:
        q.put(res)
    dist.destroy_process_group()


def _run(fn, world: int):
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.start_processes(fn, args=(world, _free_port(), q), nprocs=world, start_method="spawn", join=True)
    return q.get()


def main() -> None:
    t_one_way = _run(_p2p, 2)
    B = P2P_MB * 2**20 / t_one_way                       # bytes/s
    print(f"point-to-point gloo bandwidth B = {B / 1e9:.2f} GB/s  ({P2P_MB} MB one-way {t_one_way * 1e3:.1f} ms)")
    rows = []
    for n in WORLD_SIZES:
        meas = _run(_allreduce, n)
        for mb in SIZES_MB:
            S = mb * 2**20
            pred = 2 * (n - 1) / n * S / B
            rows.append({"N": n, "S_MB": mb, "measured_ms": meas[mb] * 1e3, "ring_model_ms": pred * 1e3,
                         "measured_over_model": meas[mb] / pred})
            print(f"N={n} S={mb:3d} MB  measured {meas[mb] * 1e3:8.2f} ms   model {pred * 1e3:8.2f} ms   "
                  f"ratio {meas[mb] / pred:5.2f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "what": "torch.distributed gloo all_reduce (float32 sum) on CPU, localhost; median of "
                f"{REPS} reps after {WARMUP} warm-up, max over ranks",
        "formula": "T_ring = 2(N-1)/N * S / B",
        "B_bytes_per_s": B, "p2p_size_MB": P2P_MB, "rows": rows,
        "torch": torch.__version__, "python": sys.version.split()[0], "cpu_count": os.cpu_count(),
        "time": time.time(),
    }, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
