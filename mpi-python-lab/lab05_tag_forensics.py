"""Lab 2.1 — Wildcard tag collision & out-of-order envelope matching.

Run:  mpirun -np 5 python lab05_tag_forensics.py

Faulty collector: recv(ANY_SOURCE, ANY_TAG) eight times and files each message
under (source, step). MPI only guarantees non-overtaking per (source, tag, comm)
pair: worker w's phase 1 always arrives before w's phase 2, but nothing orders
worker a's phase 2 against worker b's phase 1. Steps 0-3 are therefore not
"phase 1" in general.

Fix: for each phase, probe(ANY_SOURCE, tag=phase) then recv from exactly that
source/tag. Workers still arrive in any order within a phase, but phase 2 is
never consumed before every phase-1 message.

--- captured output ---
--- end ---
"""
from common import S, comm, rank, size, banner
from mpi4py import MPI

TRIALS = 20
WORKERS = size - 1


def worker():
    for phase in [1, 2]:
        payload = (S + rank * 100 + phase)
        comm.send(payload, dest=0, tag=phase)


def faulty_collector():
    """The original snippet, plus the arrival order it silently discards."""
    results, order = {}, []
    for step in range(2 * WORKERS):
        status = MPI.Status()
        val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
        results[(status.Get_source(), step)] = val
        order.append((status.Get_source(), status.Get_tag()))
    return results, order


def fixed_collector():
    results = {}
    for phase in (1, 2):  # strict phase barrier
        for _ in range(WORKERS):  # asynchronous arrival inside the phase
            status = MPI.Status()
            comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=status)
            src = status.Get_source()
            results[(src, phase)] = comm.recv(source=src, tag=phase)
    return results


def inversions(order):
    """Pairs where phase 2 of worker a was received before phase 1 of a different worker b."""
    return sum(1 for i, (a, ta) in enumerate(order) for (b, tb) in order[i + 1:]
               if ta == 2 and tb == 1 and a != b)


if __name__ == "__main__":
    banner("lab05")
    assert size >= 3, "need a collector and at least two workers"

    if rank == 0:
        print(f"FAULTY collector, {TRIALS} trials (arrival order as source:tag)")
    bad_trials = total_inv = 0
    for t in range(TRIALS):
        comm.Barrier()
        if rank == 0:
            results, order = faulty_collector()
            inv = inversions(order)
            misfiled = sum(1 for (src, step), v in results.items() if v - S - src * 100 != (1 if step < WORKERS else 2))
            bad_trials += inv > 0
            total_inv += inv
            seq = " ".join(f"{s}:{g}" for s, g in order)
            print(f"  trial {t:02d}: {seq}   inversions={inv:2d} misfiled_steps={misfiled}")
        else:
            worker()
    if rank == 0:
        print(f"  => phase 2 overtook another worker's phase 1 in {bad_trials}/{TRIALS} trials "
              f"({100 * bad_trials / TRIALS:.0f}%), {total_inv} inversions in total")

    expected = {(w, p): S + w * 100 + p for w in range(1, size) for p in (1, 2)}
    for t in range(TRIALS):
        comm.Barrier()
        if rank == 0:
            assert fixed_collector() == expected, f"trial {t}"
        else:
            worker()
    if rank == 0:
        print(f"FIXED collector (probe + per-phase tag): {TRIALS}/{TRIALS} trials reconstructed exactly")
        for p in (1, 2):
            print(f"  phase {p}: " + ", ".join(f"w{w}={expected[(w, p)]}" for w in range(1, size)))
