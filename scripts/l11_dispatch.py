"""Exploratory dispatch: charge 100 full D384 rows before choosing Q32."""

from pathlib import Path

import numpy as np

from l1_encode import check, write_json
from l11_metrics import Panel, cut, work


def dispatch(full, short):
    return short + 100 * 384 <= .75 * full


def small(panel, split):
    q, d = panel.vectors('slideon')
    q = q[panel.ids(split)]
    use = dispatch(work(q, d), work(cut(q, 32), d))
    return dict(total=len(use), routed=int(use.sum()))


def large():
    with np.load('results/full.npz') as payload:
        full, short = payload['cost_full'], payload['cost_half']
        check((short[:, 1] <= 38400).all(), 'forward bound')
        use = dispatch(full[:, 0], short[:, 0])
        charged = np.where(use, short[:, 0] + short[:, 1], full[:, 0])
        timing = np.where(use, short[:, 3], full[:, 3])
        value = np.where(use[:, None], payload['half'], payload['full'])
        return dict(total=len(use), routed=int(use.sum()), metrics=value.mean(0).tolist(),
                    read_ratio=float(charged.sum() / full[:, 0].sum()),
                    simulated_ms=np.percentile(timing, [50, 95]).tolist())


if __name__ == '__main__':
    report = dict(dev=small(Panel('panel'), 'dev'),
                  transfer=small(Panel('fresh'), 'transfer'), full=large())
    write_json(Path('results/dispatch.json'), report)
