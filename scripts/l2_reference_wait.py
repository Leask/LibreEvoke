"""Single-use CPU successor. Never restart capture or acquire its lock while waiting."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CAPTURE_RUN = 'd8803'
SCORE_RUN = 'd8804'
LOCK = 'fe0f7d69b2a7f4218774426b45fd0577f229d94323e3ae9018cdf508db07fdfb'
CAPTURE_PACKAGE = '563a539dbcf20e2642b1932e0e4da713beb9db98f0a82663b7e74855528d8894'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(folder):
    hashes = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def state(failed, done, owner_alive, age):
    if failed:
        raise RuntimeError('Parent failed')
    if done:
        return 'releasing' if owner_alive else 'ready'
    if not owner_alive or age > 1800:
        raise RuntimeError('Parent missing or stale')
    return 'capturing'


def recovery(record):
    from l2_dense_capture import GIB, LIMIT
    from l2_dense_resume import (
        BOUNDARY, COUNT, MAPPING, PREFIX, PRIOR_LOCK, PRIOR_LOG, PRIOR_LOGGED_PEAK, PRIOR_SECONDS,
    )

    prior = record['recovery']
    required = dict(source='d8801', lock=PRIOR_LOCK, log=PRIOR_LOG, mapping=MAPPING,
                    sha=PREFIX, reused=BOUNDARY, encoded=279210 - BOUNDARY, count=COUNT,
                    prior_seconds_upper=PRIOR_SECONDS, prior_logged_peak=PRIOR_LOGGED_PEAK)
    if (record['run'] != CAPTURE_RUN or record['lock'] != LOCK
            or any(prior.get(k) != v for k, v in required.items())):
        raise RuntimeError('Unexpected continuation')
    bounds = prior['cumulative_seconds_upper']
    peak = prior['resumed_peak']
    if (not PRIOR_SECONDS < bounds <= PRIOR_SECONDS + record['seconds'] < LIMIT
            or not 0 < peak <= 22 * GIB or record['summary']['peak'] != max(peak, PRIOR_LOGGED_PEAK)
            or record['files']['mapping.npz'] != MAPPING or len(record['files']) != 1097):
        raise RuntimeError('Continuation bounds')
    checkpoints = record['timings']
    t = [checkpoints[str(i)] for i in (32, 256, 4096, 65536, BOUNDARY + 512, BOUNDARY + 4096, 279210)]
    if (t[:4] != [5.97, 39.87, 658.45, 8990.75] or not PRIOR_SECONDS < t[4] < t[5] < t[6] < bounds):
        raise RuntimeError('Continuation timing')


def verify_prefix(job, record):
    from l2_dense_capture import windows
    from l2_dense_resume import BOUNDARY, PREFIX

    recovery(record)
    chain = hashlib.sha256()
    for a, b in windows(279210):
        if b > BOUNDARY:
            break
        note = f'document-{a:06d}.json'
        data = (job / note).read_bytes()
        if hashlib.sha256(data).hexdigest() != record['files'][note]:
            raise RuntimeError('Prefix record changed')
        chain.update(data)
    if chain.hexdigest() != PREFIX:
        raise RuntimeError('Incorrect continuation prefix')


def gate(root, lock, pid):
    job = root / 'results' / CAPTURE_RUN
    check = job / 'lock.json'
    if sha(check) != lock or package(root / 'code' / CAPTURE_RUN) != CAPTURE_PACKAGE:
        raise RuntimeError('Unexpected parent lock')
    if (root / 'results' / SCORE_RUN).exists():
        raise FileExistsError('Prior evaluation present')
    start = time.monotonic()
    while time.monotonic() - start < 19 * 3600:
        if any((root / 'logs' / (name + '.stop')).exists() for name in ('d8802', SCORE_RUN)):
            raise RuntimeError('Stopped by operator')
        stamp = max(f.stat().st_mtime for f in job.glob('document-*.json'))
        alive = Path(f'/proc/{pid}').exists()
        done = job / 'done.json'
        phase = state((job / 'failure.json').exists(), done.exists(), alive, time.time() - stamp)
        if phase == 'ready':
            if (sha(check) != lock or json.loads(done.read_bytes())['receipt'] != sha(job / 'receipt.json')):
                raise RuntimeError('Parent manifest mismatch')
            verify_prefix(job, json.loads((job / 'receipt.json').read_bytes()))
            return
        if phase == 'releasing' and time.time() - done.stat().st_mtime > 300:
            raise RuntimeError('Parent did not exit')
        print(phase, time.strftime('%FT%TZ', time.gmtime()), flush=True)
        time.sleep(10 if phase == 'releasing' else 300)
    raise TimeoutError('Parent deadline')


def main():
    code = Path(__file__).resolve().parent
    pin, pid = os.environ['REFERENCE_PACKAGE'], int(os.environ['REFERENCE_PID'])
    if sys.argv[1:] != [SCORE_RUN] or code.name != SCORE_RUN or os.environ['CUDA_VISIBLE_DEVICES'] != '-1':
        raise RuntimeError('CPU binding or run name')
    with Path(__file__).open('rb') as owner:
        fcntl.flock(owner, fcntl.LOCK_NB | fcntl.LOCK_EX)
        if package(code) != pin:
            raise RuntimeError('Unexpected worker package')
        gate(code.parents[1], LOCK, pid)
        if package(code) != pin:
            raise RuntimeError('Worker changed')
        from l2_fiqa_run import run
        from l2_reference_score import STAGE, experiment

        # The same nonblocking GPU lock is acquired by run, even for CPU jobs.
        run(STAGE, experiment)


if __name__ == '__main__':
    main()
