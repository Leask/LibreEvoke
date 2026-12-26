"""Post-decision transfer check only. Do not refit or use for model selection."""

from collections import Counter
from contextlib import chdir
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import check, digest, write_json
from l12_features import load
from l12_witness import source
from l13_eval import bootstrap, compare
from l13_scores import D, SEEDS, mean, metrics, order, read, unchanged
from l14_data import OUT
from l14_features import atoms, augment, lexical, words
from l14_rank import predict, verify_training

ORIGINAL = {'dev': .9388772145371473, 'fresh': .9075265892636576, 'wands': .7156333520689178}


def decompose(gains, mask, ranking):
    """Split DCG by judged order and judged slot occupancy, averaging both paths."""
    check(not np.any(gains[~mask]), 'Unjudged with nonzero gain')
    new_mask = mask[ranking]
    old, new = gains[mask], gains[ranking][new_mask]
    old_d, new_d = D[mask], D[new_mask]
    order_delta = (new - old) @ (.5 * (old_d + new_d))
    slots_delta = (.5 * (old + new)) @ (new_d - old_d)
    return order_delta, slots_delta, mask[:10].mean(), new_mask[:10].mean()


def judgment_bounds(y, known, ideal, delta):
    """Exact extremes when only unjudged positions in this shortlist may change."""
    unknown = np.sort(delta[~known])
    n = len(unknown)
    check(ideal @ D[:10] > 0, 'Zero ideal')
    observed = y @ delta
    lower, upper = np.inf, -np.inf
    # For fixed counts IDCG is fixed. Assign the highest grades to the
    # smallest or largest discount changes by the rearrangement inequality.
    for exact in range(n + 1):
        for partial in range(n - exact + 1):
            grades = np.repeat([3., 1., 0.], [exact, partial, n - exact - partial])
            best = np.sort(np.concatenate([ideal, grades]))[::-1][:10]
            denom = best @ D[:10]
            lower = min(lower, (observed + unknown @ grades) / denom)
            upper = max(upper, (observed + unknown[::-1] @ grades) / denom)
    return lower, upper


def sensitivity(ds, mask, ideal, rankings):
    delta = np.mean([D[np.argsort(r, axis=1)] for r in rankings], axis=0) - D
    valid = ds['ideal'] > 0
    check(np.allclose(ideal @ D[:10], ds['ideal']), 'Full ideal')
    changed = (~mask) & (abs(delta) > 1.e-12) & valid[:, None]
    bounds = [judgment_bounds(ds['gains'][i], mask[i], ideal[i], delta[i])
              for i in np.flatnonzero(valid)]
    return dict(extremes=np.mean(bounds, axis=0).tolist(),
                n_changed=int(changed.sum()), queries=int(changed.any(1).sum()),
                unknown=int((~mask[valid]).sum()))


def coverage(ds, rankings):
    with np.load('../rank-v12/data/wands.npz', allow_pickle=False) as src:
        ideal = src['ideal']
        cols = np.lexsort((src['ids'], -src['blend']), axis=1)[:, :len(D)]
        check(np.array_equal(np.take_along_axis(src['ids'], cols, 1), ds['ids']),
              'Judgment identity')
        mask = np.take_along_axis(src['judged'], cols, 1)
    values = np.mean([[decompose(y, m, r) for y, m, r in zip(ds['gains'], mask, run)]
                      for run in rankings], axis=0)
    values[:, :2] /= np.maximum(ds['ideal'][:, None], 1.e-10)
    dcg = np.mean([metrics(ds, run)[:, 0] for run in rankings], axis=0)
    delta = dcg - metrics(ds, unchanged(ds))[:, 0]
    check(np.allclose(values[:, :2].sum(1), delta, atol=1.e-10, rtol=0.), 'DCG components')
    return dict(sensitivity=sensitivity(ds, mask, ideal, rankings),
                order_ci=bootstrap(ds, values[:, 0]), slots_ci=bootstrap(ds, values[:, 1]),
                mean=mean(ds, values).tolist())


def transfer(split, hashes):
    ds = read(split)
    panel = 'panel' if split == 'dev' else split
    with chdir('../rank-v12'):
        db = source(panel)
        q = load(panel, 'query')[0]
        d = load(panel, 'document')[0]
    qids = [i for i, row in enumerate(db['query']) if split != 'dev' or row['split'] == 'dev']
    check(len(qids) == len(ds['ids']), 'Mismatched questions')
    docs = [doc['text'] for doc in db['document']]
    counts = Counter(t for doc in docs for t in set(words(doc)))
    idf = {t: np.log((len(docs) + 1.) / (.5 + counts[t]))
           for i in qids for t in words(db['query'][i]['text'])}
    features = []
    for i, ids in zip(qids, ds['ids']):
        check((ids >= 0).all(), 'Expected full list')
        text = db['query'][i]['text']
        t, x = zip(*(lexical(text, docs[j], idf) for j in ids))
        start, end = q.indptr[i:i + 2]
        signal = atoms(q.data[start:end], d[ids][:, q.indices[start:end]].toarray())
        features.append((augment(t), augment(x), augment(signal)))
    ds['t'], ds['xtra'], ds['a'] = [np.stack(a) for a in zip(*features)]
    base = metrics(ds, unchanged(ds))
    check(abs(mean(ds, base)[0] - ORIGINAL[split]) < 1.e-9, 'Legacy baseline')
    runs = {}
    effects = {}
    for arm in ('S', 'XA'):
        rankings = [order(predict(ds, f'{arm}-{s}', hashes), ds['ids']) for s in SEEDS]
        runs[arm] = [metrics(ds, r) for r in rankings]
        if split == 'wands':
            effects[arm] = coverage(ds, rankings)
    student = np.mean(runs['XA'], axis=0)
    reference = np.mean(runs['S'], axis=0)
    return dict(coverage=effects, base=mean(ds, base).tolist(), scores=mean(ds, reference).tolist(),
                combined=mean(ds, student).tolist(), n=int((ds['ideal'] > 0).sum()),
                seeds=[mean(ds, v).tolist() for v in runs['XA']],
                vs_base=compare(ds, student, base), vs_scores=compare(ds, student, reference))


if __name__ == '__main__':
    torch.set_num_threads(1)
    audit = json.loads((OUT / 'audit.json').read_text())
    check(audit['promote'] and audit['lock'] == digest(OUT / 'lock.json'), 'Decision first')
    hashes = verify_training()
    results = {}
    for split in ORIGINAL:
        results[split] = transfer(split, hashes)
        print(split, results[split]['vs_base'])
    write_json(OUT / 'transfer.json', dict(code=digest(Path(__file__)),
                                          audit=digest(OUT / 'audit.json'), results=results))
