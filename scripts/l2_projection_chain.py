"""Single-use, sequential handoff on Rio, after the frozen Hindi run."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STAGES = (
    ('w8501', 'l2_projection_teacher.py', 'L2.85a-Band-WeMM', True),
    ('w8504', 'l2_projection_band.py', 'L2.85b-Band-fit', True),
    ('w8505', 'l2_projection_band_eval.py', 'L2.85c-Band-score', False),
)


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def program(name, pin):
    path = ROOT / 'code' / name
    hashes = {p.name: sha(p) for p in path.iterdir() if p.is_file()}
    raw = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()
    require(hashlib.sha256(raw).hexdigest() == pin, 'Code drift ' + name)
    return hashes


def read(name, stage):
    path = ROOT / 'results' / name
    require(not (path / 'failure.json').exists(), 'Failed ' + name)
    signature = sha(path / 'receipt.json')
    require(signature == json.loads((path / 'done.json').read_text())['receipt'], 'Receipt ' + name)
    data = json.loads((path / 'receipt.json').read_text())
    require(data['run'] == name and data['stage'] == stage and data['lock'] == sha(path / 'lock.json'), name)
    return signature, data


def resources(gpu):
    kib = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    enough = kib > 24 * 2 ** 20 and shutil.disk_usage(ROOT).free > 12 * 2 ** 30 and os.getloadavg()[0] < 8
    with (ROOT / 'gpu0.lock').open('rb') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    if not enough or not gpu:
        return enough

    def query(arg):
        cmd = ['nvidia-smi', '-i', '0', arg, '--format=csv,noheader,nounits']
        return subprocess.check_output(cmd, text=True, timeout=20).strip()

    busy = query('--query-compute-apps=pid')
    util, free = map(int, query('--query-gpu=utilization.gpu,memory.free').split(','))
    return not busy and util < 20 and free > 21504


def wait_until(check, seconds, step):
    end = time.monotonic() + seconds
    while not check():
        require(time.monotonic() < end, 'Handoff wait limit')
        time.sleep(step)


def finished():
    for name in ('h7603', 'h7604'):
        path = ROOT / 'results' / name
        require(not (path / 'failure.json').exists(), 'Previous job failed')
        if not (path / 'done.json').exists():
            return False
    sig, _ = read('h7603', 'L2.76c-mSlideOn')
    _, info = read('h7604', 'L2.76d-Hindi-transfer')
    require(info['parent'] == sig, 'Wrong predecessor')
    return True


def verify_paths(pins):
    for name, script, _, _ in STAGES:
        hashes = program(name, pins[name])
        require(script in hashes and not (ROOT / 'results' / name).exists(), 'Conflicting output')
        require(not (ROOT / 'logs' / (name + '.log')).exists(), 'Existing log')


def run(pins):
    verify_paths(pins)
    print('Waiting for h7604; not holding the GPU lock', flush=True)
    wait_until(finished, 3 * 3600, 90)
    parent = '2b3739f77ec75b3b910a891bc775e0d153ba23d5793207a705384415af8f97a4'
    for name, script, stage, gpu in STAGES:
        print(time.time(), 'Waiting for resources', name, flush=True)
        wait_until(lambda: resources(gpu), 3600, 60)
        hashes = program(name, pins[name])
        require(not (ROOT / 'results' / name).exists(), 'Conflicting output')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0' if gpu else '-1')
        if name == 'w8501':
            pkg = ROOT.parent / 'L1/text-v1/pkg'
            env['PYTHONPATH'] = str(pkg) + os.pathsep + env['PYTHONPATH']
        path = ROOT / 'code' / name / script
        cmd = [sys.executable, '-s', '-B', '-u', str(path), name]
        print(time.time(), 'Starting', name, flush=True)
        with (ROOT / 'logs' / (name + '.log')).open('x') as log:
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        sig, data = read(name, stage)
        require(data['parent'] == parent and data['code'] == hashes, 'Lineage ' + name)
        for file, h in data['files'].items():
            require(sha(ROOT / 'results' / name / file) == h, 'File drift ' + name)
        if gpu:
            require(data['summary']['ready'], 'Stage failed ' + name)
        parent = sig
        print(time.time(), 'Verified', name, sig, flush=True)


if __name__ == '__main__':
    mode, first, other = sys.argv[1:]
    pins = dict(w8501=first, w8504=other, w8505=other)
    if mode == 'check':
        verify_paths(pins)
        print('Packages verified. Predecessor finished:', finished())
    else:
        require(mode == 'run', 'Unknown command')
        with Path(__file__).open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (ROOT / 'logs/chain85.log').open('x') as log:
                sys.stdout = log
                try:
                    run(pins)
                except BaseException:
                    import traceback
                    traceback.print_exc(file=log)
                    raise
