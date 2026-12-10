"""Lab 1.3 — Pickle serialization overhead vs. direct buffer protocol.

Run:  mpirun -np 4 python lab03_buffer_bench.py

--- captured output ---
--- end ---
"""
from common import S, comm, rank, banner
import statistics

import numpy as np
from mpi4py import MPI

SHAPE, WARMUP, ITERS = (4096, 4096), 2, 15

banner("lab03")
M = np.random.default_rng(S).random(SHAPE) if rank == 0 else np.empty(SHAPE)


def bench(fn):
    times = []
    for i in range(WARMUP + ITERS):
        comm.Barrier()
        t = MPI.Wtime()
        out = fn()
        comm.Barrier()  # the time covers the slowest receiver
        if i >= WARMUP:
            times.append(MPI.Wtime() - t)
    return times, out


t_pickle, got = bench(lambda: comm.bcast(M if rank == 0 else None, root=0))
pickle_sums = comm.gather(float(got.sum()), root=0)
del got
t_buf, _ = bench(lambda: comm.Bcast(M, root=0))
sums = comm.gather(float(M.sum()), root=0)

if rank == 0:
    mb = M.nbytes / 2 ** 20
    print(f"matrix {SHAPE} float64 = {mb:.0f} MiB, {ITERS} timed iterations after {WARMUP} warmups")
    print(f"{'method':<22}{'mean s':>9}{'min s':>9}{'stdev s':>9}{'GiB/s':>8}")
    for name, t in (("comm.bcast (pickle)", t_pickle), ("comm.Bcast (buffer)", t_buf)):
        m = statistics.mean(t)
        print(f"{name:<22}{m:9.4f}{min(t):9.4f}{statistics.stdev(t):9.4f}{mb / 1024 / m:8.2f}")
    print(f"speedup Bcast vs bcast: {statistics.mean(t_pickle) / statistics.mean(t_buf):.2f}x")
    assert len(set(sums)) == 1 and set(sums) == set(pickle_sums), (sums, pickle_sums)
    print(f"payload identical on all ranks after bcast and Bcast: checksum={sums[0]:.6f}")

# --- non-contiguous column slice -----------------------------------------------------
view = M[:, ::2]
if rank == 0:
    print(f"\nM[:, ::2]: shape={view.shape} strides={view.strides} "
          f"C_CONTIGUOUS={view.flags['C_CONTIGUOUS']} F_CONTIGUOUS={view.flags['F_CONTIGUOUS']}")
try:
    comm.Bcast(view, root=0)  # every rank fails locally before entering MPI, so nothing hangs
    err = None
except Exception as e:
    err = f"{type(e).__name__}: {e}"
if rank == 0:
    print(f"comm.Bcast(M[:, ::2]) -> {err}")

fixed = np.ascontiguousarray(view) if rank == 0 else np.empty((SHAPE[0], SHAPE[1] // 2))
comm.Bcast(fixed, root=0)
ok = comm.allreduce(bool(np.array_equal(fixed, M[:, ::2]) if rank == 0 else fixed.flags["C_CONTIGUOUS"]),
                    op=MPI.LAND)
col_sums = comm.gather(float(fixed.sum()), root=0)
if rank == 0:
    assert ok and len(set(col_sums)) == 1
    print(f"np.ascontiguousarray(M[:, ::2]) -> Bcast OK, strides={fixed.strides}, "
          f"identical on all ranks (checksum={col_sums[0]:.6f})")
