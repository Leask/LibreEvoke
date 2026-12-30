"""Lock the transfer panel calibration and slates before any learning."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa_run import parent, run
from l2_impact_slates import setup
from l2_transfer_panel import DOMAINS, PANEL, SIZE
from l2_view_anchor import VIEW

TRANSFER = 'd1d2421b2c43947b5274f17da0f68508a711c7a1c61a4a663e63bfaa84af0df1'


def cohort():
    root, r = parent('u6201', TRANSFER)
    old, _ = parent('u5201', VIEW)
    roles = json.loads((root / 'roles.json').read_text())
    n = SIZE * len(DOMAINS)
    check(r['order'] == PANEL and r['background'] == VIEW and roles['ids'] == roles['groups']
          and len(set(roles['groups'])) == n and roles['sources'] == list(DOMAINS) * SIZE
          and roles['folds'] == [i % 5 for i in range(SIZE) for _ in DOMAINS], 'Panel identity')
    q, lq = [sparse.load_npz(root / (k + '.npz')) for k in ('q', 'lq')]
    d, ld = [sparse.load_npz(old / (k + '.npz')) for k in ('d', 'ld')]
    check(q.shape == (n, 32768) and d.shape == (233009, 32768)
          and ld.shape == (d.shape[0], lq.shape[1]) and lq.shape[0] == n, 'Shapes')
    return roles, q, d, lq.astype(float), ld


def experiment(out):
    rows = setup(*cohort())
    path = out / 'slates.npz'
    with path.open('xb') as f:
        np.savez(f, **rows)
    summary = dict(n=len(rows['ids']), width=rows['doc'].shape[-1], scale=rows['alpha'].tolist())
    return dict(parent=TRANSFER, files={path.name: digest(path)}, summary=summary)


if __name__ == '__main__':
    run('L2.62b-transfer-slates', experiment)
