"""Run a queue of experiments (resumable, idempotent; safe with several workers).

Queue file: one job per line, `train <aq.train args>`, `baselines <aq.baselines args>`, `pepm25 <aq.pe_pm25 args>`
or `adapt <aq.adapt args>`; `#` starts a comment.

Claiming: a worker runs a job only while holding an exclusive kernel lock (fcntl.flock, non-blocking) on
results/queue_state/<queue>/<job key>.lock. The kernel drops the lock when the worker exits or crashes, so there are
no stale claims and no races. A job is finished when <job key>.done exists (checked again after the lock is taken).
aq.train also locks its own run directory, so even an orphaned training process cannot share a run.

RAM guard (across ALL queues): every running job also holds results/queue_state/_running/<worker pid>.lock. Before
starting a job, a worker waits while MemAvailable < --min-free-gb (default 6; one S0 training job uses about 2 GB of
its own memory plus the shared page cache) and any other job is running.

Stopping: SIGTERM/SIGINT to a worker terminates its current child job first (the run resumes from its last epoch).
The child also gets a parent-death signal (prctl PR_SET_PDEATHSIG), so it stops even if the worker is SIGKILLed: no
orphaned training keeps running next to the next job. Launch the worker with the env's python directly (not `conda
run`), so that the PID you see is the worker's. Failed jobs get one retry pass at the end.

Usage:
  python -m aq.queue <queue file> [--worker-id A] [--min-free-gb 6]
Resume after a crash or reboot: start the same command again.
"""
import argparse
import ctypes
import datetime as dt
import fcntl
import hashlib
import os
import re
import shlex
import signal
import subprocess
import sys
import time

from . import paths

STATE_ROOT = paths.results("queue_state")
MODULES = {"train": "aq.train", "baselines": "aq.baselines", "pepm25": "aq.pe_pm25", "adapt": "aq.adapt"}


def prewarm(paths, chunk=64 << 20):
    """Read the frame caches once so training reads them from the page cache, not the disk."""
    for p in paths:
        if os.path.exists(p):
            with open(p, "rb") as f:
                while f.read(chunk):
                    pass


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("inf")


def try_lock(path: str):
    """Return an open file holding an exclusive flock on `path`, or None if another process holds it."""
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def others_running(running_dir: str) -> bool:
    """True if any job (any queue, any worker) is running, judged by the held _running locks."""
    for name in os.listdir(running_dir):
        if not name.endswith(".lock"):
            continue
        f = try_lock(os.path.join(running_dir, name))
        if f is None:
            return True
        f.close()  # free lock = that worker is idle or gone; closing releases our probe
    return False


def log_name(kind: str, args: str) -> str:
    tag = "_".join(x.lstrip("-") for x in shlex.split(args))
    return f"{kind}_{re.sub(r'[^A-Za-z0-9._+-]', '_', tag)[:150]}.log"


_child = None


def _die_with_parent():
    """Runs in the child before exec: the kernel sends SIGTERM to it when the worker dies, however it dies."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG


def _stop(signum, frame):
    if _child is not None:
        try:
            os.kill(_child.pid, signal.SIGTERM)  # no Popen.wait here: the main thread holds its lock
        except ProcessLookupError:
            pass
    sys.exit(128 + signum)


def run_job(job, a, state, running_dir, status_path, n, total):
    """Claim and run one job; returns True if it is done (now or before)."""
    global _child
    key = hashlib.sha1(job.encode()).hexdigest()[:16]
    done = os.path.join(state, key + ".done")
    if os.path.exists(done):
        return True
    while mem_available_gb() < a.min_free_gb and others_running(running_dir):
        time.sleep(30)
    lock = try_lock(os.path.join(state, key + ".lock"))
    if lock is None:  # another worker is running this job
        return False
    if os.path.exists(done):  # finished between our first check and taking the lock
        lock.close()
        return True
    running = None
    for _ in range(100):  # another worker's probe may hold our own running lock for an instant
        running = try_lock(os.path.join(running_dir, f"{os.getpid()}.lock"))
        if running is not None:
            break
        time.sleep(0.05)
    try:
        kind, args = job.split(maxsplit=1)
        log = os.path.join(a.log_dir, log_name(kind, args))
        print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] worker {a.worker_id} ({n}/{total}) {job}",
              flush=True)
        with open(log, "a") as lf:
            _child = subprocess.Popen([sys.executable, "-u", "-m", MODULES[kind], *shlex.split(args)],
                                      cwd=paths.REPO, stdout=lf, stderr=subprocess.STDOUT,
                                      preexec_fn=_die_with_parent)
            rc = _child.wait()
            _child = None
    except Exception as e:  # a broken job line must not stop the worker
        rc = f"error {type(e).__name__}: {e}"
    with open(status_path, "a") as sf:
        sf.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{a.worker_id}\t{rc}\t{job}\n")
    if rc == 0:
        open(done, "w").close()
    else:
        print(f"  FAILED rc={rc}", flush=True)
    if running is not None:
        running.close()
    lock.close()
    return rc == 0


def main():
    global _child
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--worker-id", default="A")
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument("--log-dir", default=paths.results("logs"))
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    os.makedirs(a.log_dir, exist_ok=True)
    # PID file for scripts/stop_all.sh (stop by PID, never by pattern); removed on normal exit
    pid_file = os.path.join(a.log_dir, f"worker_{a.worker_id}.pid")
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))
    qname = os.path.basename(a.queue)
    state = os.path.join(STATE_ROOT, qname)
    running_dir = os.path.join(STATE_ROOT, "_running")
    os.makedirs(state, exist_ok=True)
    os.makedirs(running_dir, exist_ok=True)
    cache = paths.data(paths.CACHE)
    prewarm([os.path.join(cache, f) for f in ("frames256_2024.npy", "frames224_2024.npy")])
    jobs = [ln.split("#", 1)[0].strip() for ln in open(a.queue)]
    jobs = [j for j in jobs if j]
    status_path = os.path.join(a.log_dir, qname + ".status")
    failed = [j for n, j in enumerate(jobs, 1) if not run_job(j, a, state, running_dir, status_path, n, len(jobs))]
    if failed:  # one retry pass (e.g. a transient CUDA error, or a job another worker held)
        print(f"retry pass for {len(failed)} job(s)", flush=True)
        failed = [j for n, j in enumerate(failed, 1) if not run_job(j, a, state, running_dir, status_path, n, len(failed))]
    for j in failed:
        print(f"  NOT DONE: {j}", flush=True)
    print(f"QUEUE FINISHED (worker {a.worker_id})", flush=True)
    try:
        if open(pid_file).read().strip() == str(os.getpid()):
            os.remove(pid_file)
    except OSError:
        pass


if __name__ == "__main__":
    main()
