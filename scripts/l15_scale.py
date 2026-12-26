"""Post-decision checks. Match score-gap RMS using FIT without labels."""

from contextlib import chdir
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from l1_encode import bind, check, digest
from l13_eval import compare
from l13_scores import SEEDS, metrics, order, unchanged
from l14_rank import predict, verify_training
from l15_eval import describe
from l15_slates import DATA, OLD, OUT, panel, receipt
from l15_train import identity


def rms(x):
    """RMS over all ordered pairs, including the diagonal."""
    return float(np.sqrt(2 * np.var(x, axis=-1).mean()))


def residual(ds, arm, seed, states):
    if arm == 'XA':
        with chdir(OLD):
            scores = predict(ds, f'{arm}-{seed}', verify_training())
    else:
        scores = predict(ds, f'{arm}-{seed}', states)
    out = scores.astype('d') - ds['start']
    return np.where(ds['ids'] >= 0, out, 0.)


def scales(states):
    path = DATA / 'fit.npz'
    check(digest(path) == receipt('data')['sha']['fit'], 'Fit input')
    with np.load(path, allow_pickle=False) as z:
        ds = dict(z)
    check((ds['ids'] >= 0).all() and 'gains' not in ds, 'Full blind slate')
    data = {}
    for arm in ('XA', 'XA-R', 'XA-P'):
        data[arm] = [rms(residual(ds, arm, s, states)) for s in SEEDS]
    return data


def verify_trace(lock):
    files = list(Path('cache/clearml/offline').glob('*.zip'))
    check(len(files) == 1, 'ClearML logs')
    with ZipFile(files[0]) as z:
        check(z.testzip() is None, 'Broken trace')
        entries = [e for line in z.read('metrics.jsonl').splitlines() for e in json.loads(line)]
    found = {(e['metric'] + '-' + e['variant'], e['iter']): e['value'] for e in entries}
    expected = {(k, i): v for k, vs in lock['losses'].items() for i, v in enumerate(vs)}
    check(len(entries) == len(expected) and found == expected, 'Trace mismatch')
    return dict(n=len(entries), zip=files[0].name, sha=digest(files[0]))


def replay(name, powers, states):
    report = receipt('audit')['panels'][name]
    src = DATA / ('ranks-' + name + '.npz')
    check(report['sha'] == digest(src), 'Rank mismatch')
    ds = panel(name)
    baseline = metrics(ds, unchanged(ds))
    with np.load(src, allow_pickle=False) as z:
        for key in ('ids', 'start', 'total', 'ideal', 'judged', 'gains'):
            check(np.array_equal(ds[key], z[key]), 'Alignment: ' + key)
        p = np.mean([metrics(ds, r) for r in z['XA-P']], axis=0)
        result = {}
        for arm in ('XA', 'XA-R'):
            rankings, changes = [], []
            for i, seed in enumerate(SEEDS):
                delta = residual(ds, arm, seed, states)
                check(np.array_equal(order(ds['start'] + delta, ds['ids']), z[arm][i]),
                      'Original replay')
                ratio = powers['XA-P'][i] / powers[arm][i]
                rankings.append(order(ds['start'] + ratio * delta, ds['ids']))
                changes.append(ratio)
            row, values = describe(ds, rankings, baseline)
            result[arm] = dict(factors=changes, scaled=row, prior_minus_scaled=compare(ds, p, values))
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(lock['config'] == identity() and
          receipt('audit')['lock'] == digest(OUT / 'lock.json'), 'Decision first')
    trace = verify_trace(lock)
    values = scales(lock['states'])
    print(values)
    panels = {k: replay(k, values, lock['states']) for k in ('given', 'eval', 'wands')}
    result = dict(rms=values, panels=panels, code=digest(Path(__file__)), trace=trace,
                  audit=digest(OUT / 'audit.json'))
    bind(OUT / 'scale.json', result)
    print(trace['n'])
