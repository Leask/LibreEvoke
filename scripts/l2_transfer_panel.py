"""Two new TRAIN domains after removing all earlier L2.52 and L2.54 groups."""

from collections import Counter
import json

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_disjoint import allocate
from l2_evidence_supply import components, roster
from l2_fiqa import bm25, sha
from l2_fiqa_run import matrix, parent, run, save
from l2_impact_slates import SOURCE
from l2_view_anchor import VIEW
from l2_views import encode, manifest, ordered_pairs

DOMAINS = ('nq', 'hotpotqa')
SIZE = 1024
PANEL = 26201


def select(qs, gold, comp, excluded, size=SIZE):
    counts = Counter()
    first = {k: [] for k in DOMAINS}
    for i, c in enumerate(comp):
        if c == i and c not in excluded:
            domain = qs[i]['subset']
            counts[domain] += 1
            if domain in first:
                first[domain].append(i)
    check(all(counts[k] >= size for k in DOMAINS), 'Panel too small')
    order = [sorted(first[k], key=lambda c: sha(f'{PANEL}/{c}'))[:size] for k in DOMAINS]
    ids = [c for pair in zip(*order, strict=True) for c in pair]
    check(not excluded.intersection(ids) and len(set(ids)) == len(ids), 'Role overlap')
    folds = [i % 5 for i in range(size) for _ in DOMAINS]
    return dict(ids=ids, groups=ids, sources=list(DOMAINS) * size, folds=folds,
                gold=[gold[i] for i in ids]), dict(counts)


def roles():
    root, _ = parent('u5201', VIEW)
    prior, _ = parent('u5401', SOURCE)
    qs, gold, text = roster()
    comp = components(qs, gold, text)
    left = ordered_pairs(qs, gold, text, comp)
    check(left == json.loads((root / 'roles.json').read_text()), 'L2.52 identity')
    old = set(left['groups'])
    right, _ = allocate(qs, gold, comp, old)
    check(right == json.loads((prior / 'roles.json').read_text()), 'L2.54 identity')
    excluded = old.union(right['groups'])
    check(len(excluded) == 3925 and len(set(comp)) == 9544, 'Exclusion')
    panel, counts = select(qs, gold, comp, excluded)
    check(counts == dict(fever=122, nq=2733, hotpotqa=2764), 'Counts')
    return root, panel, counts, [qs[i]['query'] for i in panel['ids']]


def experiment(out):
    root, panel, counts, query = roles()
    files = {'roles.json': save(out / 'roles.json', panel)}
    docs, patched = manifest()
    d = sparse.load_npz(root / 'd.npz')
    stats = encode(out, query, docs, patched, d, files)
    lq, ld = bm25(query, docs)
    prior = sparse.load_npz(root / 'ld.npz')
    check(prior.shape == ld.shape and (prior != ld).nnz == 0 and np.isfinite(lq.data).all(), 'BM25')
    files['lq.npz'] = matrix(out / 'lq.npz', lq)
    multiple = Counter(k for k, v in zip(panel['sources'], panel['gold'], strict=True) if len(v) > 1)
    return dict(parent=SOURCE, background=VIEW, order=PANEL, files=files,
                summary=dict(n=len(query), docs=d.shape[0], multiple=dict(multiple),
                             remaining_before_selection=counts, **stats))


if __name__ == '__main__':
    run('L2.62a-transfer', experiment, gpu=True)
