"""Evaluate locked models. No score fitting or model selection here."""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l13_eval import bootstrap, compare
from l13_scores import SEEDS, mean, metrics, order, unchanged
from l13_train import net, preferences
from l14_rank import predict, verify_training, view
from l14_transfer import decompose
from l15_slates import DATA, OLD, OUT, local_view, panel, receipt
from l15_train import ARMS, identity


@torch.inference_mode()
def rank(ds, arm, states):
    if arm in ('S', 'XA'):
        with chdir(OLD):
            hashes = verify_training()
            scores = [predict(ds, f'{arm}-{s}', hashes) for s in SEEDS]
    else:
        scores = []
        x = torch.from_numpy(view(ds, arm.split('-')[0]))
        model = net(x.shape[-1], False).eval()
        for s in SEEDS:
            key = f'{arm}-{s}'
            path = Path('states') / (key + '.pt')
            check(digest(path) == states[key], 'State mismatch')
            model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            scores.append(preferences(model, x, torch.from_numpy(ds['start'])).numpy())
    return np.stack([order(v, ds['ids']) for v in scores])


def describe(ds, ranks, baseline):
    values = [metrics(ds, r) for r in ranks]
    avg = np.mean(values, 0)
    parts = np.mean([[decompose(y, m, r) for y, m, r in zip(ds['gains'], ds['judged'], run)]
                     for run in ranks], 0)
    parts[:, :2] /= np.maximum(ds['ideal'][:, None], 1.e-10)
    check(np.allclose(parts[:, :2].sum(1), (avg - baseline)[:, 0], atol=1.e-9, rtol=0.),
          'Components do not reconcile')
    row = dict(metrics=mean(ds, avg).tolist(), delta=compare(ds, avg, baseline),
               seeds=[float(mean(ds, v - baseline)[0]) for v in values],
               parts=mean(ds, parts).tolist(), order_ci=bootstrap(ds, parts[:, 0]))
    return row, avg


def evaluate(name, states):
    ds = panel(name)
    valid = ds['ids'] >= 0
    base = metrics(ds, unchanged(ds))
    result = dict(n=int((ds['ideal'] > 0).sum()), valid=int(valid.sum()),
                  judged=int(ds['judged'].sum()), base=mean(ds, base).tolist(),
                  no_hit=int(((ds['gains'].sum(1) == 0) & (ds['ideal'] > 0)).sum()))
    arrays = dict(ids=ds['ids'], gains=ds['gains'], judged=ds['judged'], ideal=ds['ideal'],
                  total=ds['total'], start=ds['start'])
    scores, runs = {}, {}
    head = local_view(ds)
    for arm in ['S', 'XA'] + (list(ARMS) if states else []):
        views = [(arm, ds)]
        if arm in ('S', 'XA'):
            views.append((arm + '-local', head))
        for key, inp in views:
            ranks = rank(inp, arm, states)
            runs[key], scores[key] = describe(ds, ranks, base)
            arrays[key] = ranks
    if name != 'eval':
        with chdir(OLD):
            if name == 'given':
                prior = receipt('audit')['rows']
                old = [prior[k]['metrics'] for k in ('start', 'S', 'XA')]
            else:
                prior = receipt('transfer')['results']['wands']
                old = [prior[k] for k in ('base', 'scores', 'combined')]
        now = [result['base'], runs['S']['metrics'], runs['XA']['metrics']]
        check(np.allclose(now, old, atol=1.e-9, rtol=0.), 'Historical replay')
    comparisons = [('XA', 'S'), ('XA-local', 'XA'), ('S-local', 'S')]
    if states:
        comparisons += [('XA-R', 'S-R'), ('XA-P', 'XA-R'), ('XA-P', 'XA')]
    result['contrasts'] = {a + '/' + b: compare(ds, scores[a], scores[b])
                           for a, b in comparisons}
    dest = DATA / ('ranks-' + name + '.npz')
    np.savez(dest, **arrays)
    print(name, result['base'], {k: round(v['delta']['gain'], 6) for k, v in runs.items()})
    return dict(result, runs=runs, sha=digest(dest))


def decision(panels):
    if 'XA-P' not in panels['eval']['runs']:
        return dict(support=False)
    row = panels['eval']['runs']['XA-P']
    diff = row['delta']
    return dict(effect=diff['gain'] >= .003, confidence=diff['ci'][0] > 0.,
                seeds=min(row['seeds']) > 0., recall=diff['r10_delta'] >= -.005,
                judged_order=row['parts'][0] > 0.,
                wands=panels['wands']['runs']['XA-P']['delta']['gain'] >= 0.)


if __name__ == '__main__':
    torch.set_num_threads(1)
    check(not (OUT / 'audit.json').exists(), 'Already audited')
    lock = receipt('lock')
    check(lock['config'] == identity(), 'Experiment changed')
    panels = {k: evaluate(k, lock['states']) for k in ('given', 'eval', 'wands')}
    checks = decision(panels)
    bind(OUT / 'audit.json', dict(panels=panels, checks=checks, promote=all(checks.values()),
                                 lock=digest(OUT / 'lock.json')))
    print(checks)
