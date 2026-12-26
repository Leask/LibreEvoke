"""Sequential L1.1 encoder queue on Rio. Run from the isolated experiment root."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from l1_encode import check

# SPARSEUP's mixed-length batch failed the .998 reference agreement check.
BATCH = {'9B': 16, '5B': 16, 'pplx': 12, 'slideon': 16, 'sparseup': 1}


def launch(model, panel):
    import torch

    env = os.environ.copy()
    check(env.get('CUDA_VISIBLE_DEVICES') == '0', 'Use only GPU0')
    check(torch.cuda.device_count() == 1, 'Single GPU expected')
    if model in ('9B', '5B'):
        env['PYTHONPATH'] = str(Path('pkg').resolve()) + ':' + env['PYTHONPATH']
    completed = Path('out') / model / panel / 'done.json'
    if completed.exists():
        print('already encoded', completed)
        return
    # Utilization can reflect the previous child for one sampling interval.
    for attempt in range(3):
        usage = subprocess.check_output([
            'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
            '--format=csv,noheader,nounits',
        ], text=True)
        used, util = map(int, usage.strip().split(','))
        check(used < 256, f'busy: {usage}')
        if util < 6:
            break
        check(attempt < 2, f'busy: {usage}')
        time.sleep(2)
    path = Path('data') / f'{panel}.json'
    check(path.exists(), str(path))
    start = time.monotonic()
    print(model, panel, 'start', time.time(), flush=True)
    subprocess.run([
        sys.executable, '-B', '-u', 'code/l11_encode.py', model, '--batch',
        str(BATCH[model]), '--panel', str(path),
    ], check=True, env=env)
    print(model, panel, 'elapsed', time.monotonic() - start, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('panels', nargs='+', choices=('panel', 'fresh'))
    parser.add_argument('--models', nargs='+', choices=BATCH, default=list(BATCH))
    args = parser.parse_args()
    for name in args.panels:
        for tag in args.models:
            launch(tag, name)
