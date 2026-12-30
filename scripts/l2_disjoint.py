"""New TRAIN components, same verified L2.52 background."""

from collections import Counter, defaultdict
import json

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_evidence_supply import components, roster
from l2_fiqa import bm25, sha
from l2_fiqa_run import matrix, parent, run, save
from l2_view_anchor import DOMAINS, VIEW
from l2_views import encode, manifest, ordered_pairs

ORDER = 25401
SIZE = 768


def allocate(qs, gold, comp, banned, n=SIZE):
    first = defaultdict(dict)
    source = {}
    for i, (question, c) in enumerate(zip(qs, comp, strict=True)):
        domain = question['subset']
        check(domain == source.setdefault(c, domain), 'Mixed component')
        if c not in banned:
            first[domain].setdefault(c, i)
    check(set(first) == set(DOMAINS) and banned <= source.keys(), 'Group lineage')
    counts = {k: len(v) for k, v in first.items()}
    check(min(counts.values()) >= n, 'Insufficient groups')
    order = [sorted(first[k], key=lambda c: sha(f'{ORDER}/{c}'))[:n] for k in DOMAINS]
    groups = [c for row in zip(*order, strict=True) for c in row]
    domains = list(DOMAINS) * n
    ids = [first[k][c] for k, c in zip(domains, groups, strict=True)]
    folds = [i % 5 for i in range(n) for _ in DOMAINS]
    check(len(set(groups)) == len(set(ids)) == len(ids) and not banned.intersection(groups), 'Role overlap')
    return dict(ids=ids, sources=domains, groups=groups, folds=folds, gold=[gold[i] for i in ids]), counts


def experiment(out):
    root, _ = parent('u5201', VIEW)
    previous = json.loads((root / 'roles.json').read_text())
    qs, gold, text = roster()
    comp = components(qs, gold, text)
    check(ordered_pairs(qs, gold, text, comp) == previous, 'Old roles changed')
    banned = set(previous['groups'])
    check(len(banned) == 1621, 'Old components')
    roles, counts = allocate(qs, gold, comp, banned)
    check(counts == dict(fever=890, nq=3501, hotpotqa=3532), 'Remaining components')
    files = {'roles.json': save(out / 'roles.json', roles)}
    query = [qs[i]['query'] for i in roles['ids']]
    mult = Counter(k for k, v in zip(roles['sources'], roles['gold'], strict=True) if len(v) > 1)
    print('Source', counts, len(query), 'multiple', mult, flush=True)
    docs, patched = manifest()
    d = sparse.load_npz(root / 'd.npz')
    check(d.shape == (len(docs), 32768), 'Background')
    stats = encode(out, query, docs, patched, d, files)
    lq, ld = bm25(query, docs)
    base = sparse.load_npz(root / 'ld.npz')
    check(base.shape == ld.shape and (base != ld).nnz == 0 and np.isfinite(lq.data).all(), 'Lexical')
    files['lq.npz'] = matrix(out / 'lq.npz', lq)
    return dict(parent=VIEW, order=ORDER, files=files,
                summary=dict(n=len(query), excluded=len(banned), counts=counts,
                             multiple=dict(mult), docs=d.shape[0], **stats))


if __name__ == '__main__':
    run('L2.54a-disjoint', experiment, gpu=True)
