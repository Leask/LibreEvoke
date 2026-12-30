"""Bounded TRAIN producer invoked by an exclusive supervisor."""

import fcntl
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import sys
import time
import unittest

from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_visibility_pilot import package


PARENTS = {
    'f3001': 'f5b7fe5d423eea90f3d3d688f6f8e7b09f56c05c4f0ba8e2e78da3f58132ad8a',
    'tf3001': 'fe5d1d7459ec435187fb1d7440d866b298f9d9ffb6c853b0c45a366de7270e75',
}


def main(run, digest, inherited):
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    require(re.fullmatch('t(?:[abc]31|[de]33)[0-9]{2}', run)
            and here == ROOT / 'code' / run, 'Producer')
    draw = run.startswith('ta')
    extended = run.startswith('te')
    gpu = extended or run.startswith(('tb', 'td'))
    cpu_cap, wall_cap = (129000, 129000) if extended else (900, 1200)
    path = ROOT / 'supply.lock' if draw else ROOT.parent / 'L2/gpu0.lock'
    require(os.path.samestat(os.fstat(inherited), path.stat()), 'Lock file')
    fcntl.flock(inherited, fcntl.LOCK_EX | fcntl.LOCK_NB)
    code = package(here)
    require(sha(encode(code)) == digest, 'Producer package')
    for parent, pin in PARENTS.items():
        require(sha(encode(package(ROOT / 'code' / parent))) == pin, 'Parent code')
    require(len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 15
            and 0 < resource.getrlimit(resource.RLIMIT_CPU)[0] <= cpu_cap
            and os.environ['CUDA_VISIBLE_DEVICES'] == ('0' if gpu else '-1')
            and os.environ['HF_HUB_OFFLINE'] == '1', 'Execution limits')
    out = ROOT / 'results' / run
    out.mkdir()
    try:
        start = time.monotonic()
        try:
            with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                raise ValueError('Review online tracking')
        except OSError:
            pass
        stage = {'d': 'L3.3 pilot', 'e': 'L3.3 corpus'}.get(run[1], 'L3.1' + run[1])
        lock = dict(stage=stage, run=run, pid=os.getpid(), start=time.time(),
                    cpu=list(os.sched_getaffinity(0)), package=digest, code=code,
                    offline=True, clearml_tcp=False, parent_packages=PARENTS)
        save(out / 'lock.json', lock)
        suite = unittest.defaultTestLoader.discover(str(here), pattern='test_l3_*.py')
        tests = unittest.TextTestRunner().run(suite)
        expected = {'a': 36, 'b': 2, 'c': 5, 'd': 6, 'e': 8}
        require(tests.wasSuccessful() and tests.testsRun == expected[run[1]]
                and not tests.skipped, 'Tests')
        if draw:
            from l3_train_pack import prepare
        else:
            import torch
            import transformers
            require(str(torch.__version__) == '2.9.1+cu128'
                    and transformers.__version__ == '5.11.0'
                    and not torch.cuda.is_initialized(), 'Environment')
            require(not subprocess.check_output([
                'nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                '--format=csv,noheader,nounits']).strip(), 'GPU occupied')
            if extended:
                from l3_train_extend import extend as prepare
            elif run.startswith('td'):
                from l3_train_encode import pilot as prepare
            elif gpu:
                from l3_train_features import extract as prepare
            else:
                from l3_train_fit import run as prepare
        summary = prepare(out)
        require(sys.modules['torch'].cuda.is_initialized() == gpu, 'Device drift')
        require(code == package(here), 'Producer drift')
        for parent, pin in PARENTS.items():
            require(sha(encode(package(ROOT / 'code' / parent))) == pin, 'Parent drift')
        usage = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = time.monotonic() - start
        seconds = usage.ru_utime + usage.ru_stime
        require(seconds < cpu_cap and elapsed < wall_cap
                and usage.ru_maxrss < 10 * 2 ** 20, 'Budget')
        require(not os.path.lexists(ROOT / 'logs' / (run + '.stop')), 'Stopped')
        receipt = save(out / 'receipt.json', dict(
            **lock, result=summary, tests=tests.testsRun,
            cpu_seconds=seconds, elapsed=elapsed, peak_kib=usage.ru_maxrss))
        save(out / 'done.json', dict(sha256=receipt))
        fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        print('Done', run, receipt, flush=True)
    except Exception as exc:
        save(out / 'failure.json', dict(error=type(exc).__name__, time=time.time()))
        raise


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
