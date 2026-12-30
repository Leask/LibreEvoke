"""L3.6 restricted projection or joint replay, never both in one invocation."""

import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import unittest

import l3_accept_verify as evidence
from l3_dense_job import LOCKS, health, offline, peak_kib, retained
from l3_supply_run import encode, save, sha
from l3_train_guard import HERE, ROOT, check, digest, environment, package


def sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run_stage(root, run, pin, pins, guard):
    full = evidence.parents(root, pins)
    guard()
    if run.startswith('tx'):
        from l3_train_projection import extract

        blob = extract(root)
        path = root / 'results' / run / 'prior.npz'
        with path.open('xb') as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        archive = sha(blob)
        evidence.corpus.projection(evidence.raw(path), archive)
        result = dict(documents=1280, projection=archive)
    else:
        blob = evidence.bridge(root, pin, pins)
        guard()
        report = evidence.corpus.audit(root, *pins[:2], blob, pins[5], guard)
        result = dict(audit=report, decision=evidence.decision(report, full, pins))
        check(blob == evidence.bridge(root, pin, pins), 'Changed archive')
    guard()
    check(evidence.parents(root, pins) == full, 'Parent drift')
    return result


def preflight():
    suite = unittest.defaultTestLoader.loadTestsFromNames(evidence.SUITE)
    tests = unittest.TextTestRunner().run(suite)
    check(tests.wasSuccessful() and tests.testsRun == evidence.TESTS and not tests.skipped,
          'Preflight')
    return tests.testsRun


def worker(run, pin, cpu, owner, descriptors, pins):
    start = time.monotonic()
    budget, wall, gib = evidence.limits(run)
    check(os.sched_getaffinity(0) == {cpu} and os.nice(0) >= 15
          and resource.getrlimit(resource.RLIMIT_CPU)[0] == budget
          and os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
          and os.environ['HF_HUB_OFFLINE'] == '1', 'Environment')

    def guard():
        check(os.getppid() == owner and time.monotonic() - start < wall, 'Supervision')
        retained(descriptors)
        health(run, [])
        evidence.available(ROOT, run, pins)
        check(peak_kib(resource.getrusage(resource.RUSAGE_SELF)) < gib * 2 ** 20, 'RSS')
        torch = sys.modules.get('torch')
        check(not torch or not torch.cuda.is_initialized(), 'CUDA state')

    guard()
    offline()
    out = ROOT / 'results' / run
    out.mkdir()
    try:
        lock = dict(run=run, package=pin, start=time.time(), supervisor=owner,
                    pid=os.getpid(), cpu=cpu, offline=True, pins=pins)
        locked = save(out / 'lock.json', lock)
        tests = preflight()
        guard()
        result = run_stage(ROOT, run, pin, pins, guard)
        guard()
        check(package() == pin, 'Source drift')
        usage = resource.getrusage(resource.RUSAGE_SELF)
        seconds = usage.ru_utime + usage.ru_stime
        elapsed = time.monotonic() - start
        check(0 < seconds < budget and 0 < elapsed < wall, 'Worker limits')
        receipt = save(out / 'receipt.json', dict(**lock, lock=locked, result=result,
                       tests=tests, peak_kib=peak_kib(usage), peak_cuda=0,
                       cpu_seconds=seconds, elapsed=elapsed))
        save(out / 'done.json', dict(sha256=receipt))
        sync(out)
        print('Decision', result.get('decision', 'projection_only'), flush=True)
        print('Done', run, receipt, flush=True)
    except BaseException as exc:
        save(out / 'failure.json', dict(error=type(exc).__name__, time=time.time()))
        raise


def supervise(run, pin, cpu, descriptors, pins):
    retained(descriptors)
    evidence.available(ROOT, run, pins)
    health(run, [], initial=True)
    check(cpu in os.sched_getaffinity(0) and package() == pin, 'CPU or source')
    offline()
    budget, wall, gib = evidence.limits(run)
    log = ROOT / 'logs' / (run + '.log')
    final = log.with_suffix('.exit.json')
    check(not any(os.path.lexists(p) for p in (
        ROOT / 'results' / run, ROOT / 'tmp' / run, log, final)), 'Existing job')
    env = environment(run)
    env.update(CUDA_VISIBLE_DEVICES='-1', HF_MODULES_CACHE=env['TMPDIR'])
    python = ROOT.parent / 'L1/L1-venv/bin/python'
    owner = os.getpid()
    cmd = [str(python), '-B', '-u', str(HERE / 'l3_accept_job.py'), 'work',
           run, pin, str(cpu), str(owner), *map(str, descriptors), *pins]
    status = dict(run=run, package=pin, cpu=cpu, supervisor=owner, start=time.time(), pins=pins)
    start = time.monotonic()

    def poll():
        retained(descriptors)
        health(run, [])
        evidence.available(ROOT, run, pins)
        check(time.monotonic() - start < wall, 'Wall limit')

    with log.open('xb') as stream:
        stream.write(encode(status) + b'\n')
        stream.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, pass_fds=descriptors,
                                stdout=stream, stderr=subprocess.STDOUT)
        status.update(cause=None, pid=proc.pid)
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    poll()
                    try:
                        info = Path(f'/proc/{proc.pid}/status').read_text()
                    except FileNotFoundError:
                        continue
                    if 'VmHWM:' in info:
                        check(int(info.split('VmHWM:')[1].split()[0]) < gib * 2 ** 20, 'RSS')
            poll()
            check(package() == pin, 'Source drift')
        except BaseException as exc:
            status['cause'] = type(exc).__name__
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            stream.write(f'Exit {proc.returncode}\n'.encode())
            stream.flush()
            os.fsync(stream.fileno())
    status.update(code=proc.returncode, log_sha256=digest(log), end=time.time())
    save(final, status)
    sync(log.parent)
    check(status['code'] == 0 and status['cause'] is None, 'Job failure')


if __name__ == '__main__':
    os.umask(0o077)
    mode, name, fingerprint, core, *tail = sys.argv[1:]
    check(HERE == ROOT / 'code' / name and package() == fingerprint, 'Code')
    if mode == 'start':
        evidence.inputs(name, tail)
        with LOCKS[0].open('rb') as first, LOCKS[1].open('rb') as second:
            supervise(name, fingerprint, int(core), (first.fileno(), second.fileno()), tail)
    else:
        check(mode == 'work' and len(tail) >= 3, 'Worker')
        evidence.inputs(name, tail[3:])
        cap = evidence.limits(name)[0]
        os.nice(15)
        os.sched_setaffinity(0, {int(core)})
        resource.setrlimit(resource.RLIMIT_CPU, (cap, cap + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        worker(name, fingerprint, int(core), int(tail[0]), tuple(map(int, tail[1:3])), tail[3:])
