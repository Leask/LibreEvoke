"""Single held retrieval audit of article-conditioned impact learning."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_answer_evaluate import stats
from l2_answer_metrics import metrics, reference
from l2_evidence_supply import norm
from l2_fiqa_run import ROOT, parent, run
import l2_siblings as model
import l2_sw_fit as training

NAMES = ('Hybrid', 'Semantic', 'Lexical', *model.HEADS)
FIELDS = ('ndcg', 'recall', 'coverage', 'strict', 'same', 'outside')


def measure(scores, group, page, verify):
    if not group:
        return np.array([0., 0., 0., -1., -1., -1.])
    idx, label = np.array(group).T
    y = 1 + 2 * label
    chosen = np.zeros_like(y, bool)
    out = metrics(scores, idx, y, chosen)
    if verify:
        np.testing.assert_allclose(out, reference(scores, idx, y, chosen), rtol=1.e-12, atol=1.e-12)
    pos, neg = idx[label == 1], idx[label == 0]
    pairs = .5 + .5 * np.sign(scores[pos, None] - scores[neg][None, :])
    roots = page[pos, None] == page[neg][None, :]
    outside = np.broadcast_to(~roots.any(axis=0), roots.shape)
    details = [pairs[m].mean() if m.any() else -1. for m in (roots, outside)]
    return np.array([*out[:3], out[-1], *details])


def readout(channels, labels, page):
    tr = [(q, d.T.tocsr().astype(float)) for q, d in channels]
    scores = []
    for a in range(0, len(labels), 16):
        values = sum((u[a:a + 16] @ v).toarray() for u, v in tr)
        for j, row in enumerate(values):
            scores.append(measure(row, labels[a+j], page, a+j < 32))
    return np.stack(scores)


def verify_cost(arms):
    for name in model.HEADS:
        np.testing.assert_array_equal(arms['Hybrid'], arms[name])


def analyze(scores, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(model.SEED)
    draws = rng.integers(len(sizes), size=(4096, len(sizes)))
    den = sizes[draws].sum(1)
    check(len(sizes) >= 320, 'Groups')
    means, delta = {}, {}
    candidate = scores['Sibling']
    for name in NAMES:
        x = scores[name]
        check(np.isfinite(x).all() and x.shape == (len(groups), len(FIELDS)), 'Result shape')
        check(np.array_equal(candidate >= 0., x >= 0.), 'Common coverage')
        means[name] = {}
        for j, field in enumerate(FIELDS):
            v = x[:, j]
            keep = v >= 0.
            means[name][field] = float(v[keep].mean()) if keep.any() else None
        if name == 'Sibling':
            continue
        delta[name] = {}
        for j, field in enumerate(FIELDS[:2]):
            diff = candidate[:, j] - x[:, j]
            sample = np.bincount(inverse, weights=diff)[draws].sum(1) / den
            delta[name][field] = dict(mean=float(diff.mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                                      better=int((diff > 1.e-9).sum()), worse=int((diff < -1.e-9).sum()))

    def beats(name, gap):
        item = delta[name]['ndcg']
        return item['mean'] >= gap and item['ci'][0] > 0.

    frozen = all(beats(k, .005) for k in ('Hybrid', 'Semantic'))
    controls = all(beats(k, .002) for k in ('DF', 'Mix', 'Sham'))
    recall = all(delta[k]['recall']['ci'][0] >= -.002 for k in ('Hybrid', 'Semantic'))
    count = dict(zip(FIELDS, (candidate >= 0.).sum(0).tolist(), strict=True))
    return dict(summary=dict(n=len(groups), groups=len(sizes), frozen=frozen, controls=controls, recall=recall,
                             advance=frozen and controls and recall), eligible=count, means=means, difference=delta)


def experiment(out, key='j6503', stage='L2.65c-siblings', source=training.SW, extra=()):
    pin = json.loads((ROOT / 'results' / key / 'done.json').read_text())['receipt']
    home, meta = parent(key, pin)
    check(meta['stage'] == stage and meta['shuffle_seed'] == model.SEED, 'Fit stage')
    for module in (model, training, *extra):
        path = Path(module.__file__)
        check(meta['code'][path.name] == digest(path), 'Code')
    with np.load(home / 'heads.npz', allow_pickle=False) as data:
        weights = dict(data)
    for arm in model.HEADS:
        np.testing.assert_array_equal(weights[arm], meta['fits'][arm]['weights'])
    version, topics, _, roles, page, q, d = training.corpus(source)
    check(meta['parent'] == version, 'Fit lineage')
    lq, ld = [sparse.load_npz(home / f'{k}.npz') for k in ('lq', 'ld')]
    n = len(roles['sets']['fit'])
    labels = training.targets(roles, 'readout', source)
    queries = [q[n:].astype(float), lq[n:].astype(float) * meta['summary']['alpha']]
    docs = [d, ld]
    bins = [model.sibling(m, page, model.SEED + j) for j, m in enumerate(docs)]
    for channel, (_, v, control) in zip(('semantic', 'lexical'), bins, strict=True):
        check(float((v != control).mean()) == meta['changed'][channel], 'Control repeatability')
    scores, cost, visits, under = {}, {}, {}, {}
    for name in NAMES:
        channels = []
        under[name] = 0
        for i in range(2):
            if name == ('Lexical', 'Semantic')[i]:
                continue
            original = docs[i]
            result = original
            if name in weights:
                w = weights[name][6 * i:6 * (i + 1)]
                result, hits = model.compile_index(original, bins[i], w, name == 'Sham')
                under[name] += hits
                check(np.array_equal(result.indptr, original.indptr)
                      and np.array_equal(result.indices, original.indices), 'Support')
            channels.append((queries[i], result))
        cost[name], visits[name] = stats(channels)
        scores[name] = readout(channels, labels, page)
        print('Completed', name, len(scores[name]), flush=True)
    verify_cost(visits)
    check(all(cost[k] == cost['Hybrid'] for k in model.HEADS), 'Storage')
    report = analyze(scores, [norm(x) for x in topics[n:]])
    path = out / 'scores.npz'
    with path.open('xb') as f:
        np.savez(f, **scores, **{'df_' + k: v for k, v in visits.items()})
    return dict(parent=pin, files={path.name: digest(path)}, underflow=under, cost=cost, bootstrap_seed=model.SEED,
                no_positive=sum(not any(y for _, y in g) for g in labels), **report)


if __name__ == '__main__':
    run('L2.65d-retrieval', experiment)
