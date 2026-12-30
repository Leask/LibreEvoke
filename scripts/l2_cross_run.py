"""Read verified FIT-only artifacts. Lock positions before computing switches."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_angle_parent import CONTROL, C_SHA, DENSE
from l2_cross import assess, center, plan, shuffled, switches
from l2_probe_run import read
from l2_project_run import inputs, TEACHER
import l2_screen as base

Z_SHA = '91ba0684b025e98b3eccacb086eed7c51a24575918808fe94221d64c2632e9b5'


def candidates(parent, z, t):
    root = base.ROOT / 'results/z02'
    rc = read(root / 'receipt.json')
    check(read(root / 'done.json')['receipt'] == digest(root / 'receipt.json') == Z_SHA
          and not (root / 'failure.json').exists()
          and rc['parent'] == parent and rc['teacher'] == TEACHER
          and digest(root / 'audit.npz') == rc['audit'], 'z02 receipt')
    with np.load(root / 'audit.npz', allow_pickle=False) as ref:
        check(np.array_equal(ref['zero'], z) and np.array_equal(ref['dense'], t)
              and ref['ids'].shape == (1536, 256), 'z02 reference')
        return ref['ids'][:, :100]


def replay():
    rc = read(CONTROL / 'receipt.json')
    check(read(CONTROL / 'done.json')['receipt'] == digest(CONTROL / 'receipt.json') == C_SHA
          and not (CONTROL / 'failure.json').exists()
          and digest(CONTROL / 'lock.json') == rc['lock'], 'c01 receipt')
    rows = np.array(read(CONTROL / 'lock.json')['training_rows'])[:, 0]
    check(len(rows) == len(set(rows)) == 199 and rows.min() >= 0 and rows.max() < 256, 'Replay')
    return rows


def exposure(layout, freq, popular, q, df, n):
    words = q[layout[:, :2].ravel()].indices
    work = df[words]
    hot = work[work >= .1 * n]
    visits = work.reshape(-1, 64).sum(1)
    titles = layout[:, 2:]
    hits = freq[titles]
    return dict(visits=int(work.sum()), high_df=int(hot.sum()),
                high_fraction=float(hot.sum() / work.sum()) if work.sum() else None,
                p95_visits=float(np.quantile(visits, .95)) if visits.size else None,
                mean_visits=float(visits.mean()) if visits.size else None,
                freq=float(hits.mean()) if hits.size else None, max_freq=int(hits.max(initial=0)),
                popular=int(popular[titles].sum()), groups_popular=int(popular[titles].any(1).sum()))


def run(out):
    parent, q, d, lq, ld, scale, alpha, z, dq, dd, t, _, _, _, sizes = inputs()
    top = candidates(parent, z, t)
    n = len(dd)
    offsets = np.r_[0, sizes.cumsum()][::32]
    blocks = np.repeat(np.column_stack((offsets[:-1], offsets[1:])), 32, axis=0)
    common = np.zeros_like(top, dtype=bool)
    for i, row in enumerate(top):
        common[i] = (lq[i:i + 1] @ ld[row].T).toarray().ravel() > 0
    layouts = plan(top, common, blocks, n)
    with (out / 'layout.npz').open('xb') as f:
        np.savez(f, **layouts)
    lock = digest(out / 'layout.npz')
    human = np.isin(layouts['local'][:, 0], replay())
    dense = read(DENSE / 'receipt.json')['calibration']['dense']
    freq = np.bincount(top.ravel(), minlength=n)
    popular = np.zeros(n, dtype=bool)
    popular[np.argsort(-freq, kind='stable')[:int(np.ceil(.01 * n))]] = True
    df = np.diff(d.tocsc().indptr)
    arms, matrices, costs = {}, dict(human=human), {}
    for name, rows in layouts.items():
        check(np.unique(rows[:, :2]).size == 2 * len(rows)
              and np.unique(rows[:, 2:]).size == 8 * len(rows)
              and np.array_equal(rows[:, 0], layouts['local'][:, 0]), 'Reuse')
        lex, sem, teacher = [np.empty((len(rows), 2, 8)) for _ in range(3)]
        for i, row in enumerate(rows):
            pair, ids = row[:2], row[2:]
            for a, b in blocks[pair]:
                check(not ((ids >= a) & (ids < b)).any(), 'Same block')
            lex[i] = alpha * (lq[pair] @ ld[ids].tocsc().T).toarray()
            sem[i] = (q[pair] @ d[ids].tocsc().T).toarray().astype(float) / scale
            teacher[i] = dq[pair].astype(float) @ dd[ids].astype(float).T
        hybrid = sem + lex
        r = center(teacher / dense - hybrid)
        arms[name] = dict(r=r, **switches(teacher, hybrid, popular[rows[:, 2:]]))
        costs[name] = exposure(rows, freq, popular, q, df, n)
        for key, value in dict(lex=lex, hybrid=hybrid, teacher=teacher, r=r).items():
            matrices[name + '_' + key] = value
    with (out / 'bank.npz').open('xb') as f:
        np.savez(f, **matrices, shuffled=shuffled(arms['local']['r']))
    return dict(**assess(arms, human), parent=parent, teacher=TEACHER, control=C_SHA,
                source=Z_SHA, layout=lock, bank=digest(out / 'bank.npz'), work=costs,
                dense_scale=dense, top_freq=int(freq.max()), popular_slots=int(freq[popular].sum()),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = run(out)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            print(json.dumps(dict(checks=report['checks'], receipt=sig)), flush=True)
            base.save(out / 'done.json', dict(receipt=sig))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
