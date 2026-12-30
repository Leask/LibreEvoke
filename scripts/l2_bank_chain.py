"""Wait on exactly one training process, never start training from CPU."""

import argparse
import fcntl
import os
from pathlib import Path
import select
import time
import traceback

from l1_encode import check, digest
from l2_bank_judge import evaluate
from l2_probe_run import read
import l2_screen as base


def wait(job, pid):
    parent = base.ROOT / 'results' / job
    if not (parent / 'done.json').is_file():
        fd = os.pidfd_open(pid)
        try:
            cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            script = base.ROOT / 'code' / job / 'l2_bank_train.py'
            check(cmd[-2:] == [bytes(script), job.encode()], 'Unexpected training process')
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            print('Awaiting', job, pid)
            check(any(e & select.POLLIN for _, e in poll.poll(900000)), 'Training not finished')
        finally:
            os.close(fd)
    check(not (parent / 'failure.json').exists()
          and read(parent / 'done.json')['receipt'] == digest(parent / 'receipt.json'),
          'Parent incomplete')
    return parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    parser.add_argument('job')
    parser.add_argument('pid', type=int)
    args = parser.parse_args()
    check(args.evaluation.isalnum() and args.job.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'Unsafe CPU launch')
    parent = wait(args.job, args.pid)
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            info = evaluate(parent)
            base.save(out / 'receipt.json', dict(**info, elapsed=time.monotonic() - start))
            checksum = digest(out / 'receipt.json')
            base.save(out / 'done.json', dict(receipt=checksum))
            print(checksum, info['checks'])
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
