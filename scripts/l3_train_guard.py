"""Single-writer Rio supervisor for an immutable T2 document extension."""

import fcntl
import hashlib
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


ROOT = Path.home() / 'Working/LibEvoke/L3'
OLD = ROOT.parent / 'L2'
HERE = Path(__file__).resolve().parent
LIMIT = 129000
GIB = 2 ** 30


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def digest(path):
    check(path.resolve() == path and path.is_file(), 'File')
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def package():
    files = {p.name: digest(p) for p in HERE.iterdir()}
    raw = json.dumps(files, separators=(',', ':'), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def gpu(query):
    cmd = ['nvidia-smi', '-i', '0', '--query-' + query, '--format=csv,noheader,nounits']
    return subprocess.check_output(cmd, text=True, timeout=8).strip()


def guard(run):
    for root, names in ((ROOT, ('supply', 'L3', 'g3001', 'j3002', run)),
                        (OLD, ('d8802', 'd8803', 'd8804'))):
        for name in names:
            check(not os.path.lexists(root / 'logs' / (name + '.stop')), 'Stop marker')
    mem = Path('/proc/meminfo').read_text().split('MemAvailable:')[1]
    check(min(shutil.disk_usage(ROOT).free, int(mem.split()[0]) * 1024) >= 16 * GIB,
          'Memory or disk')


def setup(cpu):
    os.nice(15)
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_CPU, (LIMIT, LIMIT + 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def environment(run):
    tmp = ROOT / 'tmp' / run
    tmp.mkdir()
    l1 = ROOT.parent / 'L1'
    imports = (HERE, ROOT / 'code/f3001', ROOT / 'code/tf3001', l1 / 'text-v1/pkg')
    env = dict(HOME=str(Path.home()), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONNOUSERSITE='1',
               BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', PYTHONHASHSEED='0',
               HF_MODULES_CACHE=str(OLD / 'cache/hf_modules'), HF_HOME=str(l1 / 'cache/hf'),
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               CUDA_VISIBLE_DEVICES='0', TOKENIZERS_PARALLELISM='false',
               PYTHONPATH=os.pathsep.join(map(str, imports)))
    for key in ('XDG_CACHE_HOME', 'TORCH_HOME', 'CUDA_CACHE_PATH',
                'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'TMPDIR'):
        env[key] = str(tmp)
    return env


def monitor(proc, start, run):
    next_gpu = 0.
    while proc.poll() is None:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guard(run)
            now = time.monotonic()
            check(now - start < LIMIT, 'Time')
            try:
                status = Path(f'/proc/{proc.pid}/status').read_text()
            except FileNotFoundError:
                continue
            if 'VmHWM:' in status:
                check(int(status.split('VmHWM:')[1].split()[0]) < 10 * 2 ** 20, 'RSS')
            if now >= next_gpu:
                owners = set(gpu('compute-apps=pid').split())
                check(not (owners - {str(proc.pid)}), 'Contention')
                next_gpu = now + 25


def supervise(run, pin, cpu, lock):
    guard(run)
    check(package() == pin and cpu in os.sched_getaffinity(0), 'Source or CPU')
    check('3090' in gpu('gpu=name') and int(gpu('gpu=memory.free')) >= 21504
          and not gpu('compute-apps=pid'), 'Busy GPU')
    try:
        with socket.create_connection(('100.116.110.26', 8008), timeout=2):
            raise ValueError('Review online tracking')
    except OSError:
        pass
    log = ROOT / 'logs' / (run + '.log')
    terminal = log.with_suffix('.exit.json')
    check(not os.path.lexists(terminal) and not os.path.lexists(ROOT / 'results' / run),
          'Run already exists')
    cmd = [str(ROOT.parent / 'L1/L1-venv/bin/python'), '-B', '-u',
           str(HERE / 'l3_train_run.py'), run, pin, str(lock.fileno())]
    env = environment(run)
    record = dict(run=run, package=pin, cpu=cpu, start=time.time(), cause=None)
    start = time.monotonic()
    with log.open('xb') as file:
        file.write((json.dumps(record) + '\n').encode())
        file.flush()
        proc = subprocess.Popen(cmd, env=env, cwd=ROOT, pass_fds=(lock.fileno(),),
                                preexec_fn=lambda: setup(cpu), stdout=file,
                                stderr=subprocess.STDOUT)
        try:
            monitor(proc, start, run)
        except BaseException as exc:
            record['cause'] = f'{type(exc).__name__}: {str(exc)[:160]}'
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            file.write(f'Exit {proc.returncode}\n'.encode())
            file.flush()
            os.fsync(file.fileno())
    record.update(end=time.time(), code=proc.returncode, pid=proc.pid, log_sha256=digest(log))
    with terminal.open('x') as file:
        json.dump(record, file)
        file.flush()
        os.fsync(file.fileno())
    check(not record['cause'] and record['code'] == 0 and package() == pin, 'Exit')


if __name__ == '__main__':
    os.umask(0o077)
    name, fingerprint, core = sys.argv[1:]
    check(re.fullmatch(r'te33[0-9]{2}', name) and HERE == ROOT / 'code' / name, 'Run')
    with (OLD / 'gpu0.lock').open('rb') as gpu_lock, (ROOT / 'supply.lock').open('rb') as supply:
        for handle in (gpu_lock, supply):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(name, fingerprint, int(core), gpu_lock)
