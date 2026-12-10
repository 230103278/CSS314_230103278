"""Shared machine-bound seed S and run banner for every lab script."""
import os

# One BLAS thread per rank: 8 ranks x 12 BLAS threads on 12 logical CPUs would thrash.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import getpass
import hashlib
import socket

from mpi4py import MPI

USER, HOST = getpass.getuser(), socket.gethostname()
S = int(hashlib.sha256(f"{USER}@{HOST}".encode()).hexdigest()[:8], 16)

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


def banner(lab):
    """Collective: rank 0 prints user, host, S and every rank's PID."""
    pids = comm.gather(os.getpid(), root=0)
    if rank == 0:
        print(f"[{lab}] user={USER} host={HOST} S={S} np={size} pids={pids}", flush=True)
