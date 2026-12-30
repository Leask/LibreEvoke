"""Transfer a source-only correction diagnostic to the other development bank."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l1139_reciprocal import ARMS
from l1140_run import source
from l1141_run import PARENTS
from l1142_gaptest import gap_columns, two_way

ROOT = Path('../ranknull-v1141')
LOCK = {k: PARENTS[k] for k in (
    'radial-v1140', 'reciprocal-v1139', 'inject-v1135', 'supervision-v1134',
)}
LOCK[ROOT.name] = '0432595676a6a77e0ea6f2e32b4cf0202f739a1fa72bf2617fa6ab8925b31f7b'


def config():
    files = ['l1-142-gaptest.md', 'l1142_gaptest.py', 'l1142_run.py', 'test_l1142.py']
    for name, h in LOCK.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs=LOCK)


def run(small):
    old = json.loads((ROOT / 'results/fit.json').read_text())['scores']
    path = ROOT / 'data/fit.npz'
    check(digest(path) == old['data'], 'Parent coordinates')
    rows = [(key, panels['matched'], v[1, :, ARMS.index('soft')])
            for key, _, panels, v, _ in source()]
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for i in ([1] if small else range(5)):
            banks = {}
            parent = old['history'][str(i)]
            for key, pairs, score in rows:
                prefix = key + str(i)
                rank, y = z[prefix + 'rank'], z[prefix + 'sign']
                x = z[prefix + 'x'][:, 2:]
                check(x.shape == (512, 8), 'Cell contrasts')
                g = gap_columns(score[i], pairs, rank, y)
                banks[key] = (rank, y, g, x)
            out[str(i)] = two_way(banks, parent['parts']['cells']['cross'])
    return dict(history=out, passed=all(v['passed'] for v in out.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    if mode == 'fit':
        check(scores['history']['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, scores['passed'])


if __name__ == '__main__':
    main()
