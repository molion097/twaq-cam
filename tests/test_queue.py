"""Two queue workers on one queue file never run the same job, and every job runs exactly once."""
import os
import subprocess
import sys
import time

import pytest

from aq import paths as P
from aq import queue as Q


def test_try_lock_exclusive(tmp_path):
    p = str(tmp_path / "x.lock")
    a = Q.try_lock(p)
    assert a is not None
    # a second open file description in the same process is still excluded by flock
    assert Q.try_lock(p) is None
    a.close()
    b = Q.try_lock(p)
    assert b is not None
    b.close()


def test_lock_released_when_holder_dies(tmp_path):
    p = str(tmp_path / "y.lock")
    holder = subprocess.Popen([sys.executable, "-c",
                               f"import fcntl,time; f=open({p!r},'a'); fcntl.flock(f, fcntl.LOCK_EX); "
                               "print('held', flush=True); time.sleep(60)"], stdout=subprocess.PIPE)
    assert holder.stdout.readline().strip() == b"held"
    assert Q.try_lock(p) is None
    holder.kill(); holder.wait()
    f = Q.try_lock(p)
    assert f is not None
    f.close()



def test_two_workers_run_each_job_once(tmp_path, monkeypatch):
    """Run two real workers on a queue of fake jobs (a stub module that records its argument and sleeps)."""
    proj = tmp_path / "proj"
    (proj / "code" / "aq").mkdir(parents=True)
    (proj / "code" / "data" / "cache").mkdir(parents=True)  # default data root <repo>/data (aq/paths.py)
    rec = tmp_path / "ran.txt"
    # stub 'aq' package: aq.train appends its args to ran.txt
    (proj / "code" / "aq" / "__init__.py").write_text("")
    (proj / "code" / "aq" / "paths.py").write_text(open(P.__file__).read())
    (proj / "code" / "aq" / "train.py").write_text(
        "import sys, time\n"
        f"open({str(rec)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "time.sleep(0.5)\n")
    src = open(Q.__file__).read()
    (proj / "code" / "aq" / "queue.py").write_text(src)
    qf = tmp_path / "q.txt"
    qf.write_text("\n".join(f"train --job {i}" for i in range(8)) + "\n")
    env = {k: v for k, v in os.environ.items() if k not in ("AQ_DATA", "AQ_RESULTS")}
    env["PYTHONPATH"] = str(proj / "code")
    procs = [subprocess.Popen([sys.executable, "-m", "aq.queue", str(qf), "--worker-id", w, "--min-free-gb", "0"],
                              cwd=str(proj / "code"), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
             for w in ("A", "B")]
    for p in procs:
        p.wait(timeout=100)
    ran = sorted(open(rec).read().split("\n")[:-1])
    assert ran == sorted(f"--job {i}" for i in range(8))  # each exactly once
    # both workers ran at least one job (a job start line is "[<time>] worker <id> (<n>/<total>) <job>")
    outs = [p.stdout.read().decode() for p in procs]
    for w, o in zip(("A", "B"), outs):
        assert f"] worker {w} (" in o, o


def test_child_dies_with_sigkilled_worker(tmp_path):
    """A training child must not outlive its worker (PR_SET_PDEATHSIG), even when the worker is SIGKILLed."""
    import signal as _signal
    proj = tmp_path / "proj"
    (proj / "code" / "aq").mkdir(parents=True)
    (proj / "code" / "data" / "cache").mkdir(parents=True)  # default data root <repo>/data (aq/paths.py)
    pidfile = tmp_path / "child.pid"
    (proj / "code" / "aq" / "__init__.py").write_text("")
    (proj / "code" / "aq" / "paths.py").write_text(open(P.__file__).read())
    (proj / "code" / "aq" / "train.py").write_text(
        f"import os, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    (proj / "code" / "aq" / "queue.py").write_text(open(Q.__file__).read())
    qf = tmp_path / "q.txt"
    qf.write_text("train --job 1\n")
    w = subprocess.Popen([sys.executable, "-m", "aq.queue", str(qf), "--min-free-gb", "0"], cwd=str(proj / "code"),
                         env={**{k: v for k, v in os.environ.items() if k not in ("AQ_DATA", "AQ_RESULTS")},
                              "PYTHONPATH": str(proj / "code")}, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.1)
    child = int(pidfile.read_text())
    w.send_signal(_signal.SIGKILL); w.wait()
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(child, _signal.SIGKILL)
    raise AssertionError("child outlived its SIGKILLed worker")
