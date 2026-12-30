"""Audit pre-squash behavior on FIT rows from fixed checkpoints only."""

import math

import numpy as np
from scipy import sparse
import torch

from l1_encode import check
from l2_fiqa_run import parent, run
from l2_impact import features, impacts
from l2_impact_evaluate import TRAIN
from l2_impact_slates import SOURCE, cohort
from l2_partner import ViewHead, batch_data
from l2_posting_features import Interact
from l2_posting_fit import ATOM

POSTING = '42da1ee28b8058e5c575ae23e6791dbd3235137a7348e71a4134823af9887103'


def quantile(x):
    return np.percentile(x, [1., 50., 99.]).tolist()


def audit(raw, w):
    check(np.isfinite(raw).all() and raw.shape == w.shape, 'Logits')
    p = w / w.sum(1, keepdims=True)

    def spread(x):
        mean = (p * x).sum(1, keepdims=True)
        return np.sqrt((p * (x - mean) ** 2).sum(1))

    active = w > 0.
    same = np.all((raw > 3.) | ~active, axis=1) | np.all((raw < -3.) | ~active, axis=1)
    factor = np.tanh(raw)
    slope = 1. - factor ** 2
    return dict(raw=quantile(raw[active]), within=quantile(spread(raw)),
                realized=quantile(spread(factor)), same=float(same.mean()),
                saturated=float((slope[active] < .01).mean()), slope=float((p * slope).sum(1).mean()))


def data_fit():
    roles, q, d, _, _ = cohort()
    source, _ = parent('u5401', SOURCE)
    owner = sparse.load_npz(source / 'win.npz')
    with np.load(source / 'tokens.npz', allow_pickle=False) as f:
        data = batch_data(q, owner, f['states'], f['offsets'], d.getnnz(axis=0), 'cpu')
    rows = np.flatnonzero(np.asarray(roles['folds']) != 0)
    inputs = {k: v[rows] if k != 'states' else v for k, v in data.items()}
    result = features(inputs)
    raw = inputs['states'][inputs['token'].gather(1, inputs['keep'])].float()
    torch.testing.assert_close(raw * math.sqrt(768.), result['x'][:, :, :768], atol=0., rtol=0.)
    return result, raw


@torch.no_grad()
def experiment(out):
    torch.set_num_threads(1)
    post, p = parent('i5801', POSTING)
    atom, a = parent('t5601', ATOM)
    old, _ = parent('p5402', TRAIN)
    t, raw = data_fit()
    base = t['base']
    x = t['x']
    w = base.numpy().astype(float)
    raw_norm = quantile(torch.linalg.vector_norm(raw[base > 0.], dim=1).numpy())
    effective = quantile(torch.linalg.vector_norm(x[:, :, :768][base > 0.], dim=1).numpy())
    with np.load(post / 'table.npz', allow_pickle=False) as f:
        table, perm = f['table'], f['perm']
    report = {}
    for k in ('Repair', 'Compete', 'Atom', 'Posting', 'Identity', 'Displaced'):
        special = k in p['traces']
        model = Interact() if special else ViewHead()
        if special:
            path = post / f'{k}.npz'
        elif k == 'Atom':
            path = atom / 'Atom.npz'
        else:
            path = old / f'{k}-0.npz'
        with np.load(path, allow_pickle=False) as saved:
            model.load_state_dict({h: torch.from_numpy(saved[h]) for h in model.state_dict()})
        z = x
        if special:
            ids = t['keys'].numpy()
            code = table[perm[ids] if k == 'Identity' else ids]
            z = torch.cat([x, torch.from_numpy(code).float()], dim=2)
        raw = torch.cat([model.net(y).squeeze(-1) for y in z.split(32)]).numpy().astype(float)
        r = audit(raw, w)
        if special:
            common = torch.cat([model.common(y).squeeze(-1) for y in x.split(32)]).numpy()
            r['common'] = quantile(common[w > 0.])
            r['interaction'] = quantile((raw - common)[w > 0.])
        y = torch.cat([impacts(model, v, b) for v, b in zip(z.split(32), base.split(32), strict=True)])
        pred = y.numpy().astype(float)
        tv = .5 * np.abs(pred / pred.sum(1, keepdims=True) - w / w.sum(1, keepdims=True)).sum(1)
        r['tv'] = float(tv.mean())
        if special or k == 'Atom':
            ref = (p if special else a)['table'][k]['moved']
            check(abs(r['tv'] - ref) < 1.e-5, 'Movement drift')
        report[k] = r
    summary = dict(n=len(x), raw_norm=raw_norm, effective=effective,
                   unit=raw_norm[0] >= .99 and raw_norm[2] <= 1.01,
                   collapsed=[k for k, r in report.items() if r['same'] >= .9])
    return dict(parent=POSTING, summary=summary, table=report)


if __name__ == '__main__':
    run('L2.59-scale', experiment)
