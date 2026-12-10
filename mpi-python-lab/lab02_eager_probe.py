"""Lab 1.2 — Eager limit threshold & the synchronous deadlock trap.

Run:  mpirun -np 2 python lab02_eager_probe.py

Rank 0 drives the probe: every step launches a fresh `mpirun -np 2 ... --child N`
in its own process group. In the child, both ranks call blocking Send *before*
Recv. A 2-second watchdog thread inside each child kills it if Send never returns
(mpi4py releases the GIL inside MPI calls, so the thread can still run).
Deadlock is monotone in N (once a message is above the eager limit, any bigger
one is too), so the boundary can be found with a binary search: first over k
(N = 2^k, k = 4..20), then over the exact N inside the boundary interval.

--- captured output ---
--- end ---
"""
from common import S, comm, rank, banner
import hashlib
import os
import signal
import subprocess
import sys
import threading

import numpy as np

TIMEOUT = 2.0


def child(n):
    peer = 1 - rank
    buf = np.full(n, rank, dtype=np.int64)
    rbuf = np.empty(n, dtype=np.int64)
    comm.Barrier()

    def watchdog():
        print(f"DEADLOCK rank={rank} N={n}", flush=True)
        os._exit(124)

    t = threading.Timer(TIMEOUT, watchdog)
    t.daemon = True
    t.start()
    comm.Send(buf, dest=peer, tag=10)  # both ranks send first: circular wait above eager limit
    comm.Recv(rbuf, source=peer, tag=10)
    t.cancel()
    assert (rbuf == peer).all()
    comm.Barrier()
    if rank == 0:
        print(f"OK N={n}", flush=True)


def deadlocks(n):
    """Run one probe step in a clean sub-job; True if the watchdog fired."""
    mpirun = os.path.join(os.path.dirname(sys.executable), "mpirun")
    # Strip the parent job's Open MPI / PMIx variables so the nested mpirun starts its own job.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PRTE_"))}
    p = subprocess.Popen([mpirun, "-np", "2", sys.executable, os.path.abspath(__file__), "--child", str(n)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=30)  # safety net only; the 2 s watchdog lives in the child
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return True
    dead = f"OK N={n}" not in out
    print(f"  N={n:>8}  bytes={n * 8:>9}  -> {'DEADLOCK' if dead else 'ok'}", flush=True)
    return dead


def probe():
    lo, hi = 4, 20
    if not deadlocks(2 ** hi):
        print("no deadlock up to 2^20 elements")
        return None
    if deadlocks(2 ** lo):
        print("already deadlocks at 2^4 elements")
        return 2 ** lo
    print("binary search over k:")
    while hi - lo > 1:  # invariant: 2^lo ok, 2^hi deadlocks
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if deadlocks(2 ** mid) else (mid, hi)
    print(f"boundary between k={lo} and k={hi}; refining exact N:")
    a, b = 2 ** lo, 2 ** hi  # a ok, b deadlocks
    while b - a > 1:
        m = (a + b) // 2
        a, b = (a, m) if deadlocks(m) else (m, b)
    print(f"RESULT: largest safe payload = {a} x int64 = {a * 8} bytes; "
          f"deadlock from {b} x int64 = {b * 8} bytes")
    return b


def sendrecv_check(n):
    peer = 1 - rank
    send = np.full(n, S + rank, dtype=np.int64)
    recv = np.empty(n, dtype=np.int64)
    comm.Sendrecv(send, dest=peer, sendtag=10, recvbuf=recv, source=peer, recvtag=10)
    got = hashlib.sha256(recv.tobytes()).hexdigest()
    want = hashlib.sha256(np.full(n, S + peer, dtype=np.int64).tobytes()).hexdigest()
    assert got == want, (rank, n)
    lines = comm.gather(f"  rank {rank}: N={n:>8} recv sha256={got[:16]}... == sha256(S+{peer}) OK", root=0)
    if rank == 0:
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(int(sys.argv[2]))
        sys.exit(0)
    banner("lab02")
    assert comm.Get_size() == 2, "run with -np 2"
    bad = probe() if rank == 0 else None
    bad = comm.bcast(bad, root=0)
    if rank == 0:
        print("Fix: comm.Sendrecv (MPI pairs the send and receive internally, so there is no circular wait)")
    for n in sorted({bad or 2 ** 20, 2 ** 20}):
        sendrecv_check(n)
