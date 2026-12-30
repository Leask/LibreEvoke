"""Fold-held TRAIN topics only. One calibrated FP16 weight per posting."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_kp_encode import data, parent
from l4_kp_eval import frozen, measure, report
from l4_profile import split, subset
from l4_response import SEEDS, blocks, features, index, quantize
from l4_response_eval import contrast, impact, restore, write
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import LEX, array_digest, encoded, lexical, semantic, stats, traverse


def library(pins):
    bank, _, _ = parent(*pins[:2], 'bank')
    queries, _, _ = parent(*pins[2:], 'allq')
    docs, panel, _ = data()
    keep = [i for i, r in enumerate(panel) if not r['dev']]
    query = encoded(queries, 'query', [r['query'] for r in panel])
    d = encoded(bank, 'document', [r['text'] for r in docs])
    return docs, [panel[i] for i in keep], {k: a[keep] for k, a in query.items()}, d


def read_index(out, key, d, a, c, q):
    check(not c.any(), 'Unexpected slope')
    saved = index(d, a, c)
    del saved['c']
    bank, size = write(out, key, saved)
    from scipy.sparse import csc_matrix

    mat = csc_matrix((bank['a'].astype(float), bank['ids'], bank['ptr']),
                     shape=(len(a), len(bank['ptr']) - 1))
    scores, visits = traverse(semantic(q), mat.tocsr())
    return scores, visits, size


def per_fold(out, src, digests, fold, docs, rows, x, w, q, d, baseline, work, store):
    omitted = np.flatnonzero(split(rows) == fold)
    inside, train, _ = subset(rows, fold, docs)
    check(len({rows[i]['group'] for i in omitted}) == 4
          and all(not docs[i]['dev'] for i in train)
          and len(inside) + len(omitted) == len(rows), 'Fold')
    query = {k: a[omitted] for k, a in q.items()}
    sizes = set()
    for seed in SEEDS:
        for arm in 'EPRH':
            method = arm + str(seed)
            key = f'{fold}-{method}'
            model = restore(src, key, seed, 'cuda')
            with torch.no_grad():
                a, c, _ = quantize(blocks(model, x), w)
                a = a.half().cpu().numpy()
                c = c.to(torch.int8).cpu().numpy()
            check(array_digest(a[train]) == digests[str(seed)][arm]['digest'], 'Replay')
            dot, count, size = read_index(out, key, d, a, c, query)
            sizes.add(size)
            check(np.array_equal(count, work[omitted]), 'Visits')
            check(np.isnan(store[method][omitted]).all(), 'Repeated query')
            store[method][omitted] = dot + LEX * baseline['bm25'][omitted]
        print(fold, seed, 'read', flush=True)
    return sizes


def main(out, pins):
    enable()
    src = verify(ROOT / 'runs' / pins[4], pins[5])
    dense = verify(ROOT / 'runs' / pins[6], pins[7])
    check(json.loads((dense / 'summary.json').read_text())['queries'] == 137, 'Dense')
    for name in ('l4_profile', 'l4_profile_fit', 'l4_response', 'l4_response_fit', 'l4_kp_eval'):
        local = Path(__file__).with_name(name + '.py')
        check(sha(local) == sha(src.parent / 'src' / local.name), 'Different training code')
    info = json.loads((src / 'summary.json').read_text())
    docs, rows, q, d = library(pins[:4])
    check(len(rows) == 137 and len(docs) == 5583, 'Full corpus')
    scores, wl, ws = frozen(docs, rows, q, d)
    frozen_a = d['weights']
    base, work, size = read_index(out, 'base', d, frozen_a, np.zeros_like(frozen_a, np.int8), q)
    check(np.array_equal(work, ws) and np.array_equal(base, scores['sae']), 'Cold readout')
    lex = lexical([r['query'] for r in rows], [r['text'] for r in docs])[1].tocsc()
    _, lex_size = write(out, 'lex', dict(ptr=lex.indptr, ids=lex.indices, data=lex.data))
    x = torch.as_tensor(features(d), device='cuda')
    w = torch.as_tensor(frozen_a, device='cuda', dtype=torch.float32)
    store = {a + str(s): np.full_like(base, np.nan) for a in 'EPRH' for s in SEEDS}
    for fold in range(4):
        sizes = per_fold(out, src, info['folds'][str(fold)], fold, docs, rows, x, w,
                         q, d, scores, ws, store)
        check(sizes == {size}, 'Size drift')
    check(all(np.isfinite(a).all() for a in store.values()), 'Missing query')
    measured = {name: measure(s, rows) for name, s in {**scores, **store}.items()}
    for name in ('dense', 'dense_bm25'):
        m = np.load(dense / (name + '.npy'), allow_pickle=False)
        check(m.shape == measured['F'].shape and np.isfinite(m).all(), 'Reference')
        measured[name] = m
    details = {k: dict(**report(s, docs, rows), new=impact(s, scores['F'], rows))
               for k, s in {**scores, **store}.items()}
    for arm in 'EPRH':
        measured[arm] = np.mean([measured[arm + str(s)] for s in SEEDS], axis=0)
    ordinary = measured['F'][:, 2] > 0
    vs = {k: contrast(measured['E'], measured[k], rows, ordinary)
          for k in ('P', 'R', 'H', 'F', 'dense', 'dense_bm25', 'sae')}
    np.savez(out / 'metrics.npz', **measured)
    save(out / 'summary.json', dict(arms={k: a.mean(0).tolist() for k, a in measured.items()},
                                    details=details, vs=vs, sizes=dict(lex=lex_size, semantic=size),
                                    visits=stats(wl + ws), ordinary=int(ordinary.sum()),
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
