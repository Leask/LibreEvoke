"""One isolated, bounded, externally waited recovery on the Rio document host."""

import fcntl
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
import unittest

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import l3_stage_wait as stage
import l3_train_guard as guard
from l3_train_guard import HERE, OLD, ROOT, check


RUN = 'te3302'
LOCKS = OLD / 'gpu0.lock', ROOT / 'supply.lock'
CAP = 75600
TESTS = 26
LOG = ROOT / 'logs' / RUN
OUT = ROOT / 'results' / RUN
SOURCE = HERE / 'l3_train_restart.py'
PYTHON = ROOT.parent / 'L1/L1-venv/bin/python'


def paths_clear():
    paths = [OUT, ROOT / 'tmp' / RUN]
    check(not any(os.path.lexists(p) for p in paths)
          and not list(LOG.parent.glob(RUN + '.*')), 'Run exists')


def held(descriptors):
    check(len(descriptors) == 2 and len(set(descriptors)) == 2, 'Lock count')
    for path, fd in zip(LOCKS, descriptors, strict=True):
        check(path.resolve() == path and path.is_file()
              and os.path.samestat(path.stat(), os.fstat(fd)), 'Lock identity')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def healthy():
    guard.guard(RUN)
    check(not list(LOG.parent.glob('*.stop'))
          and not os.path.lexists('/run/systemd/shutdown/scheduled'), 'Stop')
    array = Path('/sys/block/md0/md')
    check((array / 'degraded').read_text().strip() == '0'
          and (array / 'sync_action').read_text().strip() == 'idle', 'Local RAID')


def idle():
    healthy()
    stage.idle()
    check('3090' in guard.gpu('gpu=name'), 'GPU model')
    mount = subprocess.check_output(
        ['findmnt', '-n', '-T', str(ROOT), '-o', 'SOURCE'], text=True, timeout=8)
    check(mount.strip() == '/dev/md0', 'Storage mount')
    synced = subprocess.check_output(
        ['timedatectl', 'show', '--property=NTPSynchronized', '--value'],
        text=True, timeout=8)
    check(synced.strip() == 'yes', 'Clock')


def offline():
    try:
        with socket.create_connection(('100.116.110.26', 8008), timeout=2):
            pass
    except OSError:
        return
    raise ValueError('Online ClearML: review tracking')


def controls(pin, cpu, fds):
    held(fds)
    check(HERE == ROOT / 'code' / RUN and str(PYTHON) == sys.executable
          and cpu in os.sched_getaffinity(0) and guard.package() == pin, 'Launch')
    idle()
    offline()


def pinned(pin):
    from l3_train_run import PARENTS
    from l3_train_terminal import files
    from l3_supply_run import sha

    code = files(HERE)
    check(sha(stage.encode(code)) == pin, 'Producer drift')
    for name, parent in PARENTS.items():
        check(sha(stage.encode(files(ROOT / 'code' / name))) == parent, 'Parent drift')
    return code, PARENTS


def selftest():
    import numpy
    import tokenizers
    import torch
    import transformers

    check(str(torch.__version__) == '2.9.1+cu128'
          and transformers.__version__ == '5.11.0' and numpy.__version__ == '2.5.5'
          and tokenizers.__version__ == '0.22.2' and sys.version_info[:3] == (3, 13, 5),
          'Runtime')
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_l3_*.py')
    status = unittest.TextTestRunner().run(suite)
    check(status.wasSuccessful() and status.testsRun == TESTS
          and not status.skipped and not torch.cuda.is_initialized(), 'Self-test')


def parent_guard(supervisor):
    # Rio is Linux. Arm first, then close the race with an already dead parent.
    import ctypes

    prctl = ctypes.CDLL(None, use_errno=True).prctl
    set_parent_death_signal = 1
    check(prctl(set_parent_death_signal, signal.SIGKILL, 0, 0, 0) == 0
          and os.getppid() == supervisor, 'Supervisor lost')


def remaining(supervisor, deadline):
    seconds = deadline - time.monotonic()
    check(os.getppid() == supervisor and 0 < seconds <= CAP, 'Expired or orphaned')
    return seconds


def work(pin, cpu, fds, supervisor, deadline):
    parent_guard(supervisor)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining(supervisor, deadline))
    start = time.monotonic()
    os.nice(15)
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_CPU, (CAP, CAP + 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check(os.getppid() == supervisor and os.nice(0) >= 15
          and os.sched_getaffinity(0) == {cpu}
          and os.environ['CUDA_VISIBLE_DEVICES'] == '0'
          and os.environ['HF_HUB_OFFLINE'] == '1', 'Isolation')
    controls(pin, cpu, fds)
    OUT.mkdir(mode=0o700)
    try:
        code, parents = pinned(pin)
        from l3_train_lineage import CHARGED, EVIDENCE, LIMIT
        from l3_train_resume import resume

        check(CAP == LIMIT, 'Budget')
        lock = dict(stage='L3.3 recovery', run=RUN, package=pin, code=code,
                    parent_packages=parents, cpu=[cpu], start=time.time(),
                    supervisor=supervisor, pid=os.getpid(), offline=True,
                    clearml_tcp=False, evidence=EVIDENCE, charged=CHARGED,
                    cap=LIMIT, boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        stage.save(OUT / 'lock.json', lock)
        selftest()
        def watch():
            remaining(supervisor, deadline)

        result = resume(OUT, idle, watch)
        watch()
        held(fds)
        healthy()
        check(os.getppid() == supervisor and pinned(pin) == (code, parents)
              and sys.modules['torch'].cuda.is_initialized(), 'Worker identity')
        usage = resource.getrusage(resource.RUSAGE_SELF)
        seconds = usage.ru_utime + usage.ru_stime
        elapsed = time.monotonic() - start
        check(max(seconds, elapsed) < CAP and usage.ru_maxrss < 10 * 2 ** 20, 'Worker cap')
        receipt = stage.save(OUT / 'receipt.json', dict(
            **lock, result=result, tests=TESTS, cpu_seconds=seconds,
            elapsed=elapsed, peak_kib=usage.ru_maxrss))
        stage.save(OUT / 'done.json', dict(sha256=receipt))
        print('Done', RUN, receipt, flush=True)
    except Exception as exc:
        stage.save(OUT / 'failure.json', dict(error=type(exc).__name__, time=time.time()))
        raise


def monitor(proc, start, fds):
    next_gpu = 0
    while proc.poll() is None:
        left = start + CAP - time.monotonic()
        check(left > 0, 'Deadline')
        try:
            proc.wait(timeout=min(5, left))
        except subprocess.TimeoutExpired:
            held(fds)
            healthy()
            now = time.monotonic()
            check(now - start < CAP, 'Wall limit')
            try:
                status = Path(f'/proc/{proc.pid}/status').read_text()
            except FileNotFoundError:
                continue
            if 'VmHWM:' in status:
                check(int(status.split('VmHWM:')[1].split()[0]) < 10 * 2 ** 20, 'RSS')
            if now >= next_gpu:
                owners = set(guard.gpu('compute-apps=pid').split())
                check(not owners - {str(proc.pid)}, 'GPU contention')
                next_gpu = now + 25


def supervise(pin, cpu, fds):
    controls(pin, cpu, fds)
    paths_clear()
    env = guard.environment(RUN)
    stamp = time.monotonic()
    owner = os.getpid()
    row = dict(run=RUN, package=pin, cpu=cpu, supervisor=owner, start=time.time(), cause=None)
    log = LOG.with_suffix('.log')
    with log.open('xb') as handle:
        handle.write(stage.encode(row) + b'\n')
        handle.flush()
        os.fsync(handle.fileno())
        cmd = [str(PYTHON), '-B', '-s', '-P', '-u', str(SOURCE), 'worker', pin,
               str(cpu), *map(str, fds), str(owner), str(stamp + CAP)]
        proc = subprocess.Popen(cmd, pass_fds=fds, env=env, cwd=ROOT,
                                stdout=handle, stderr=subprocess.STDOUT)
        try:
            monitor(proc, stamp, fds)
            held(fds)
            healthy()
            check(time.monotonic() - stamp < CAP and guard.package() == pin,
                  'Supervisor drift')
        except BaseException as exc:
            row['cause'] = f'{type(exc).__name__}: {str(exc)[:160]}'
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=max(0, min(15, stamp + CAP - time.monotonic())))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.write(f'Exit {proc.returncode}\n'.encode())
            handle.flush()
            os.fsync(handle.fileno())
    row.update(end=time.time(), pid=proc.pid, code=proc.returncode,
               log_sha256=stage.digest(log))
    stage.save(LOG.with_suffix('.exit.json'), row)
    check(row['cause'] is None and row['code'] == 0, 'Failed child')


def launch(pin, cpu):
    with LOCKS[0].open('rb') as first, LOCKS[1].open('rb') as second:
        fds = first.fileno(), second.fileno()
        controls(pin, cpu, fds)
        paths_clear()
        cmd = [str(PYTHON), '-I', '-B', '-u', str(SOURCE), 'supervise',
               pin, str(cpu), *map(str, fds)]
        proc = subprocess.Popen(cmd, cwd=ROOT, pass_fds=fds)
        print(json.dumps(stage.observe(ROOT, RUN, proc)), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    mode, fingerprint, core, *extra = sys.argv[1:]
    if mode == 'outer' and not extra:
        launch(fingerprint, int(core))
    elif mode == 'supervise' and len(extra) == 2:
        supervise(fingerprint, int(core), tuple(map(int, extra)))
    elif mode == 'worker' and len(extra) == 4:
        work(fingerprint, int(core), tuple(map(int, extra[:2])),
             int(extra[2]), float(extra[3]))
    else:
        raise ValueError('Mode or descriptor count')
