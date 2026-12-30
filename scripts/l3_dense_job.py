"""Exclusive Rio runner for L3.5 inventory (tg) and paired pilot (th)."""

import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shutil
import socket
import subprocess
import sys
import time
import unittest

from l3_train_guard import GIB, OLD, ROOT, check, digest, environment, gpu, package


HERE = Path(__file__).resolve().parent
L1 = ROOT.parent / 'L1'
LOCKS = (OLD / 'gpu0.lock', ROOT / 'supply.lock')


def check_run(name, parent):
    check(re.fullmatch('t[gh]35[0-9]{2}', name), 'Producer name')
    if name.startswith('tg'):
        check(not parent, 'No mapping parent')
    else:
        check(len(parent) == 3 and re.fullmatch('tg35[0-9]{2}', parent[0])
              and all(re.fullmatch('[0-9a-f]{64}', s) for s in parent[1:]), 'Mapping pins')


def retained(descriptors):
    check(len(descriptors) == 2, 'Lock count')
    for path, number in zip(LOCKS, descriptors, strict=True):
        check(path.resolve() == path and os.path.samestat(path.stat(), os.fstat(number)),
              'Lock identity')
        fcntl.flock(number, fcntl.LOCK_EX | fcntl.LOCK_NB)


def peak_kib(usage):
    # Darwin reports bytes; the Linux budget and signed receipt both use KiB.
    rss = usage.ru_maxrss
    return (rss + 1023) // 1024 if sys.platform == 'darwin' else rss


def health(name, parent, initial=False):
    for root, names in ((ROOT, ('supply', 'L3', 'g3001', 'j3002', name, *parent[:1])),
                        (OLD, ('d8802', 'd8803', 'd8804'))):
        for key in names:
            check(not os.path.lexists(root / 'logs' / (key + '.stop')), 'Stop')
    avail = Path('/proc/meminfo').read_text().split('MemAvailable:')[1]
    floor = (32 if initial else 8) if name.startswith('th') else 16
    check(shutil.disk_usage(ROOT).free >= 16 * GIB
          and int(avail.split()[0]) * 1024 >= floor * GIB, 'Resource floor')


def offline():
    try:
        with socket.create_connection(('100.116.110.26', 8008), timeout=2):
            raise ValueError('Review online tracking')
    except OSError:
        pass


def worker(name, pin, cpu, owner, descriptors, parent):
    from l3_dense_admit import PARENTS, TESTS, limits, mapping, sources, terminal
    from l3_dense_inventory import prepare
    from l3_dense_pilot import capture, sync_dir
    from l3_supply_run import save

    start = time.monotonic()
    use_gpu = name.startswith('th')
    budget, wall, gib = limits(name)
    check(os.sched_getaffinity(0) == {cpu} and os.nice(0) >= 15
          and resource.getrlimit(resource.RLIMIT_CPU)[0] == budget
          and os.environ['CUDA_VISIBLE_DEVICES'] == ('0' if use_gpu else '-1')
          and os.environ['HF_HUB_OFFLINE'] == '1', 'Environment')

    def guard():
        check(os.getppid() == owner and time.monotonic() - start < wall, 'Supervision')
        retained(descriptors)
        health(name, parent)
        check(peak_kib(resource.getrusage(resource.RUSAGE_SELF)) < gib * 2 ** 20, 'RSS')
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
            check(use_gpu and sys.modules['torch'].cuda.max_memory_allocated() <= 22 * GIB,
                  'CUDA budget')

    guard()
    sources(ROOT)
    offline()
    out = ROOT / 'results' / name
    out.mkdir()
    try:
        lock = dict(run=name, package=pin, start=time.time(), supervisor=owner,
                    pid=os.getpid(), cpu=cpu, offline=True, parents=PARENTS, inventory=parent)
        locked = save(out / 'lock.json', lock)
        suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_l3_dense_*.py')
        tests = unittest.TextTestRunner().run(suite)
        check(tests.wasSuccessful() and tests.testsRun == TESTS and not tests.skipped, 'Tests')
        guard()
        if use_gpu:
            from l3_dense_teacher import load
            source, plan = mapping(ROOT, pin, parent)
            guard()
            teacher, info = load(L1 / 'text-v1/models/9B')
            result = dict(teacher=info, pilot=capture(out / 'vectors', source, plan,
                                                      teacher, guard))
            terminal(ROOT, parent[0], pin, parent[1], parent[2])
        else:
            result = prepare(ROOT, out)
            result['file'] = digest(out / 'mapping.npz')
        torch = sys.modules.get('torch')
        check(bool(torch and torch.cuda.is_initialized()) == use_gpu, 'CUDA state')
        peak = torch.cuda.max_memory_allocated() if use_gpu else 0
        sources(ROOT)
        check(package() == pin, 'Source drift')
        guard()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = time.monotonic() - start
        seconds = usage.ru_utime + usage.ru_stime
        check(0 < seconds < budget and 0 < elapsed < wall, 'Worker limits')
        receipt = save(out / 'receipt.json', dict(**lock, lock=locked, result=result,
                       tests=tests.testsRun, peak_kib=peak_kib(usage), peak_cuda=peak,
                       cpu_seconds=seconds, elapsed=elapsed))
        save(out / 'done.json', dict(sha256=receipt))
        sync_dir(out)
        print('Done', name, receipt, flush=True)
    except BaseException as exc:
        save(out / 'failure.json', dict(error=type(exc).__name__, time=time.time()))
        raise


def supervise(name, pin, cpu, descriptors, parent):
    from l3_dense_admit import limits, sources
    from l3_dense_pilot import sync_dir
    from l3_supply_run import save

    retained(descriptors)
    sources(ROOT)
    health(name, parent, initial=True)
    use_gpu = name.startswith('th')
    budget, wall, gib = limits(name)
    check(cpu in os.sched_getaffinity(0), 'CPU')
    if use_gpu:
        check('3090' in gpu('gpu=name') and int(gpu('gpu=memory.free')) > 21504
              and not gpu('compute-apps=pid'), 'GPU in use')
    offline()
    log = ROOT / 'logs' / (name + '.log')
    final = log.with_suffix('.exit.json')
    check(not any(os.path.lexists(p) for p in (
        ROOT / 'results' / name, ROOT / 'tmp' / name, final, log)), 'Existing producer')
    env = environment(name)
    env['CUDA_VISIBLE_DEVICES'] = '0' if use_gpu else '-1'
    paths = [HERE, ROOT / 'code/f3001', OLD / 'code/d8803', L1 / 'text-v1/pkg']
    env['PYTHONPATH'] = os.pathsep.join(map(str, paths))
    env['HF_MODULES_CACHE'] = env['TMPDIR']
    owner = os.getpid()
    cmd = [str(L1 / 'L1-venv/bin/python'), '-B', '-u', str(Path(__file__).resolve()),
           'work', name, pin, str(cpu), str(owner), *map(str, descriptors), *parent]

    def setup():
        os.nice(15)
        os.sched_setaffinity(0, {cpu})
        resource.setrlimit(resource.RLIMIT_CPU, (budget, budget + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    status = dict(run=name, package=pin, cpu=cpu, supervisor=owner, start=time.time())
    start = time.monotonic()
    with log.open('xb') as stream:
        stream.write((json.dumps(status) + '\n').encode())
        stream.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, preexec_fn=setup,
                                pass_fds=descriptors, stdout=stream, stderr=subprocess.STDOUT)
        status.update(cause=None, pid=proc.pid)
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    health(name, parent)
                    check(time.monotonic() - start < wall, 'Timeout')
                    path = Path(f'/proc/{proc.pid}/status')
                    try:
                        info = path.read_text()
                    except FileNotFoundError:
                        continue
                    if 'VmHWM:' in info:
                        check(int(info.split('VmHWM:')[1].split()[0]) < gib * 2 ** 20, 'RSS')
                    if use_gpu:
                        owners = set(gpu('compute-apps=pid').split())
                        check(not owners - {str(proc.pid)}, 'Contention')
            health(name, parent)
            check(time.monotonic() - start < wall and package() == pin, 'Final checks')
            sources(ROOT)
        except BaseException as exc:
            status['cause'] = f'{type(exc).__name__}: {str(exc)[:120]}'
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
    sync_dir(log.parent)
    check(status['code'] == 0 and status['cause'] is None, 'Producer failure')


if __name__ == '__main__':
    os.umask(0o077)
    mode, run, fingerprint, core, *tail = sys.argv[1:]
    check_run(run, tail if mode == 'start' else tail[3:])
    check(HERE == ROOT / 'code' / run and package() == fingerprint, 'Package')
    if mode == 'start':
        with LOCKS[0].open('rb') as first, LOCKS[1].open('rb') as second:
            supervise(run, fingerprint, int(core), (first.fileno(), second.fileno()), tail)
    else:
        check(mode == 'work' and len(tail) >= 3, 'Worker arguments')
        worker(run, fingerprint, int(core), int(tail[0]), tuple(map(int, tail[1:3])), tail[3:])
