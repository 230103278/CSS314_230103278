"""Lab 1.1 — Process identity, oversubscription & pinning telemetry.

Run:
    mpirun -np 6 python lab01_topology.py
    mpirun -np 6 --bind-to core python lab01_topology.py

--- captured output ---
--- end ---
"""
from common import comm, rank, banner
import os

import psutil
from mpi4py import MPI


def ranges(cpus):
    """[0,1,2,5] -> '0-2,5'"""
    out, start = [], None
    for i, c in enumerate(cpus):
        if start is None:
            start = c
        if i + 1 == len(cpus) or cpus[i + 1] != c + 1:
            out.append(f"{start}-{c}" if c != start else f"{c}")
            start = None
    return ",".join(out)


banner("lab01")
try:
    aff = sorted(os.sched_getaffinity(0))
except AttributeError:  # non-Linux
    aff = sorted(psutil.Process().cpu_affinity())
parent = psutil.Process(os.getppid())
grand = parent.parent()
info = dict(
    rank=rank, pid=os.getpid(), ppid=parent.pid, parent=parent.name(),
    gparent=f"{grand.name()}({grand.pid})" if grand else "-",
    host=MPI.Get_processor_name(), aff=ranges(aff), ncpu=len(aff),
)
rows = comm.gather(info, root=0)
if rank == 0:
    print(f"{'rank':>4} {'pid':>8} {'ppid':>8} {'parent':<10} {'grandparent':<18} {'host':<14} {'#cpu':>4}  affinity")
    for d in sorted(rows, key=lambda d: d["rank"]):
        print(f"{d['rank']:>4} {d['pid']:>8} {d['ppid']:>8} {d['parent']:<10} {d['gparent']:<18} "
              f"{d['host']:<14} {d['ncpu']:>4}  {d['aff']}")
