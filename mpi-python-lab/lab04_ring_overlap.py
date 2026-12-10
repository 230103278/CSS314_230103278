"""Lab 1.4 — Non-blocking ring shift with latency hiding.

Run:  mpirun -np 8 --oversubscribe python lab04_ring_overlap.py

Each hop: post Irecv(left) + Isend(right), do CHUNKS slices of local mat-vec work,
then Waitall; swap buffers. After `size` hops every rank holds its own vector again.
  serialized : Waitall right after posting, then compute (no overlap)
  overlapped : compute while messages are in flight; between chunks call
               Request.Testall so Open MPI (no async progress thread) advances
               the rendezvous pipeline of the 16 MB message.

--- captured output ---
--- end ---
"""
from common import S, comm, rank, size, banner
import numpy as np
from mpi4py import MPI

N, MAT, CHUNKS, REPS = 2_000_000, 1000, 8, 5

banner("lab04")
right, left = (rank + 1) % size, (rank - 1) % size
orig = np.full(N, (S % 97) + rank * 0.5)
rng = np.random.default_rng(S + rank)
A = rng.random((MAT, MAT))   # independent local work, unrelated to the ring buffer
x = rng.random(MAT)


def work_chunk(v):
    """One slice of the 'heavy' local mat-vec inner products."""
    v = A @ v
    v /= np.linalg.norm(v)
    return v


def ring(overlap, compute=True, comm_on=True):
    send, recv = orig.copy(), np.empty(N)
    v = x.copy()
    comm.Barrier()
    t = MPI.Wtime()
    for _ in range(size):
        reqs = [comm.Irecv(recv, source=left, tag=7), comm.Isend(send, dest=right, tag=7)] if comm_on else []
        if overlap:
            for _ in range(CHUNKS):
                v = work_chunk(v) if compute else v
                MPI.Request.Testall(reqs)  # manual progress
            MPI.Request.Waitall(reqs)
        else:
            MPI.Request.Waitall(reqs)
            for _ in range(CHUNKS):
                v = work_chunk(v) if compute else v
        if comm_on:
            send, recv = recv, send
    dt = comm.allreduce(MPI.Wtime() - t, op=MPI.MAX)
    return dt, send, v


def best(**kw):
    runs = [ring(**kw) for _ in range(REPS)]
    return min(r[0] for r in runs), runs[-1][1]


t_comm, _ = best(overlap=False, compute=False)
t_comp, _ = best(overlap=False, comm_on=False)
t_ser, back_ser = best(overlap=False)
t_ovl, back_ovl = best(overlap=True)

ok = all(np.allclose(b, orig) and np.array_equal(b, orig) for b in (back_ser, back_ovl))
ok = comm.allreduce(ok, op=MPI.LAND)
if rank == 0:
    print(f"ring of {size} ranks, {N:,} float64 ({N * 8 / 2**20:.1f} MiB) per hop, {size} hops, best of {REPS}")
    print(f"  communication only          : {t_comm:7.3f} s")
    print(f"  computation only            : {t_comp:7.3f} s")
    print(f"  serialized (Waitall, then compute): {t_ser:7.3f} s")
    print(f"  overlapped (compute in flight)    : {t_ovl:7.3f} s")
    hidden = (t_ser - t_ovl) / t_comm * 100
    print(f"  overlap gain: {t_ser / t_ovl:.2f}x, {hidden:.0f}% of the communication time hidden")
    print(f"  every rank recovered its original vector after {size} hops (np.allclose): {ok}")
assert ok
