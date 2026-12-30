"""Bounded Rio runner. Stages are immutable; use only outer-pinned exits."""

from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


BASE = Path.home() / 'Working/LibEvoke'
ROOT = BASE / 'L4'


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    check(path.is_file() and path.resolve() == path, 'Not a regular local file')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifest(folder):
    return {p.name: sha(p) for p in sorted(folder.iterdir())}


def save(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('x') as out:
        json.dump(data, out, allow_nan=False, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    check(not path.exists(), 'Already published')
    tmp.rename(path)


def verify(run, pin):
    check(run.resolve() == run and run.parent == ROOT / 'runs', 'Outside runs')
    proof = run / 'exit.json'
    check(sha(proof) == pin, 'Outer exit')
    info = json.loads(proof.read_text())
    check(info['returncode'] == 0 and info['name'] == run.name
          and not (run / 'failed').exists() and info['source'] == manifest(run / 'src')
          and info['artifacts'] == manifest(run / 'done')
          and info['log'] == sha(run / 'output.log'), 'Invalid run')
    return run / 'done'


def charged(root):
    total = 0.
    for p in root.glob('*/start.json'):
        config = json.loads(p.read_text())
        if config['gpu']:
            receipt = p.parent / 'exit.json'
            total += (json.loads(receipt.read_text())['wall']
                      if receipt.exists() else config['seconds'] + 10)
    return total


def query(*args):
    return subprocess.check_output(args, text=True, timeout=8).strip()


def idle():
    gpu = query('nvidia-smi', '-i', '0', '--format=csv,noheader,nounits',
                '--query-gpu=name,utilization.gpu,memory.used,temperature.gpu')
    name, util, mem, temp = gpu.split(',')
    apps = query('nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader')
    check('3090' in name and not apps and not int(util) and int(mem) < 300
          and 0 < float(temp) < 70, 'GPU not idle')
    return gpu


def execute(run, stage, seconds, gpu, args):
    src = run / 'src'
    check(run.resolve() == run and run.parent == ROOT / 'runs' and not (run / 'start.json').exists()
          and re.fullmatch('l4_[a-z0-9_]+', stage) and 0 < seconds <= 7200, 'Invalid stage')
    check((src / (stage + '.py')).is_file() and Path(__file__).resolve() == src / 'l4_run.py',
          'Source directory')
    space = shutil.disk_usage(ROOT).free
    mem = int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1])
    check(space > 20 * 2**30 and mem > 10 * 2**20
          and Path('/sys/block/md0/md/degraded').read_text().strip() == '0'
          and Path('/sys/block/md0/md/sync_action').read_text().strip() == 'idle', 'Resource gate')
    spent = charged(run.parent)
    check(not gpu or spent + seconds + 10 <= 86400, 'Rio budget')
    dst, cache = run / 'partial', run / 'cache'
    dst.mkdir()
    cache.mkdir()
    env = dict(PATH='/usr/bin:/bin', HOME=str(Path.home()), LANG='C.UTF-8',
               TMPDIR=str(cache), XDG_CACHE_HOME=str(cache), HF_HOME=str(cache),
               CUDA_CACHE_PATH=str(cache), TRITON_CACHE_DIR=str(cache),
               TORCHINDUCTOR_CACHE_DIR=str(cache), PYTHONHASHSEED='0',
               PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               CUDA_VISIBLE_DEVICES='0' if gpu else '', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    config = dict(name=run.name, stage=stage, args=args, seconds=seconds, gpu=gpu,
                  prior_gpu_s=spent, source=manifest(src), started=time.time(),
                  available_kib=mem, disk_free=space, device=idle() if gpu else None)
    save(run / 'start.json', config)
    start = time.monotonic()
    with (run / 'output.log').open('xb') as out:
        proc = subprocess.run(['timeout', '-k', '5', str(seconds),
                               BASE / 'L1/L1-venv/bin/python', '-B', '-u',
                               src / (stage + '.py'), dst, *args],
                              env=env, cwd=run, stdout=out, stderr=subprocess.STDOUT)
    wall = time.monotonic() - start
    rc = proc.returncode
    files = manifest(dst)
    if rc == 0 and (not files or config['source'] != manifest(src)):
        rc = 125
    if rc == 0:
        dst.rename(run / 'done')
    else:
        (run / 'failed').touch(exist_ok=False)
    save(run / 'exit.json', dict(**config, wall=wall, ended=time.time(), returncode=rc,
                                 artifacts=files, log=sha(run / 'output.log')))
    print(run.name, 'exit', rc, 'wall', round(wall, 3), 'pin', sha(run / 'exit.json'))
    return rc


def main():
    os.umask(0o077)
    stage, timeout, mode, *args = sys.argv[1:]
    check(mode in ('gpu', 'cpu'), 'Mode')
    with ExitStack() as stack:
        for path in [ROOT / 'supply.lock'] + ([BASE / 'L2/gpu0.lock'] if mode == 'gpu' else []):
            check(path.resolve() == path, 'Lock path')
            lock = stack.enter_context(path.open('r+'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(Path(__file__).resolve().parents[1], stage, int(timeout), mode == 'gpu', args)


if __name__ == '__main__':
    sys.exit(main())
