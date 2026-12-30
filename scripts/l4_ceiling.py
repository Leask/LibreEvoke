"""Algebraic top-100 ceiling from existing metrics. No candidate readout."""

from pathlib import Path
import sys

import numpy as np

from l4_kp_encode import data
from l4_response import SEEDS
from l4_run import ROOT, check, save, verify


def bound(m, measurements):
    n, recall = measurements[:, :2].T
    hits = m * recall
    h = np.rint(hits).astype(int)
    check(np.all((h >= 0) & (h <= np.minimum(m, 100)) & (m > 0))
          and np.all(np.abs(h - hits) <= 1e-8), 'Invalid hit count')
    dcg = np.r_[0., np.cumsum(1 / np.log2(2 + np.arange(10)))]
    cap = dcg[h.clip(max=10)] / dcg[m.clip(max=10)]
    check(np.all((n >= 0) & (n <= cap + 1e-10)), 'Inconsistent rank')
    return np.array([cap, 1 - cap, cap - n, h == 0]).T


def main(out, name, pin):
    src = verify(ROOT / 'runs' / name, pin)
    _, rows = data()
    m = np.array([len(r['positive']) for r in rows if not r['dev']])
    check(len(m) == 137, 'Cohort')
    with np.load(src / 'metrics.npz', allow_pickle=False) as z:
        values = {k: bound(m, z[k]) for k in ('F', 'dense')}
        values['E'] = np.mean([bound(m, z['E' + str(s)]) for s in SEEDS], axis=0)
    save(out / 'summary.json', {k: a.mean(0).tolist() for k, a in values.items()})


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
