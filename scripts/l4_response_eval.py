"""Read fixed terminal weights once; all TRAIN documents compete for each topic."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_kp_eval import frozen, load, measure, report
from l4_kp_judge import cluster
from l4_response import SEEDS, compile_docs, index, new_model, ranks, walk
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import LEX, array_digest, lexical, stats


def write(out, name, payload):
    file = out / (name + '.bin')
    with file.open('xb') as f:
        for array in payload.values():
            array.tofile(f)
    with file.open('rb') as f:
        stored = {k: np.fromfile(f, v.dtype, v.size) for k, v in payload.items()}
        check(not f.read(1) and all(np.array_equal(payload[k], v) for k, v in stored.items()),
              'CSC readback')
    return stored, file.stat().st_size


def impact(scores, ref, rows):
    total = dict(positive=0, judged_low=0, unknown=0)
    for i, row in enumerate(rows):
        old = set(np.argsort(-ref[i], kind='stable')[:10])
        for j in np.argsort(-scores[i], kind='stable')[:10]:
            if j not in old:
                key = ('positive' if j in row['positive'] else
                       'judged_low' if j in row['negative'] else 'unknown')
                total[key] += 1
    return total


def contrast(a, b, rows, preserved):
    delta = a - b
    wins = [int(np.count_nonzero(sign * delta[:, 0] > 0)) for sign in (1, -1)]
    return dict(ndcg=cluster(delta[:, 0], rows), recall=cluster(delta[:, 1], rows),
                ordinary=cluster(delta[preserved, 0], [r for r, k in zip(rows, preserved,
                                                                         strict=True) if k]),
                outcomes=wins + [len(delta) - sum(wins)])


def restore(src, key, seed, device):
    model = new_model(seed, device)
    with np.load(src / (key + '.npz'), allow_pickle=False) as f:
        model.load_state_dict({k: torch.as_tensor(v, device=device) for k, v in f.items()})
    return model.eval()


def main(out, pins):
    enable()
    fit = verify(ROOT / 'runs' / pins[4], pins[5])
    info = json.loads((fit / 'summary.json').read_text())
    for name in ('l4_response', 'l4_response_fit', 'l4_kp_eval'):
        local = Path(__file__).with_name(name + '.py')
        check(sha(local) == sha(fit.parent / 'src' / local.name), 'Changed model')
    dense = verify(ROOT / 'runs' / pins[6], pins[7])
    docs, rows, q, d = load(pins[:4], dev=True)
    check(len(docs) == 5583 and len(rows) == 70 and all(r['dev'] for r in rows),
          'Held cohort')
    train = np.array([not doc['dev'] for doc in docs])
    scores, wl, ws = frozen(docs, rows, q, d)
    measured = {name: measure(s, rows) for name, s in scores.items()}
    reports = {name: report(s, docs, rows) for name, s in scores.items()}
    sizes = {}
    for name in ('dense', 'dense_bm25'):
        values = np.load(dense / (name + '.npy'), allow_pickle=False)
        check(values.shape == measured['F'].shape and np.isfinite(values).all(), 'Reference')
        measured[name] = values
    inv = lexical([r['query'] for r in rows], [doc['text'] for doc in docs])[1].tocsc()
    _, sizes['lex'] = write(out, 'lex', dict(ptr=inv.indptr, ids=inv.indices, data=inv.data))
    base = index(d, d['weights'], np.zeros_like(d['weights'], np.int8))
    _, sizes['F'] = write(out, 'F', {k: v for k, v in base.items() if k != 'c'})
    for arm in ('E', 'P', 'M', 'H'):
        for seed in SEEDS:
            key = arm + str(seed)
            model = restore(fit, key, seed, 'cuda')
            a, c = compile_docs(model, d, 'cuda')
            check(array_digest(a[train], c[train]) == info['fit'][key]['fit'], 'Reorder drift')
            check(arm != 'M' or not c.any(), 'Main only')
            posting, sizes[key] = write(out, key, index(d, a, c))
            dot, calls = walk(q, ranks(q, arm, seed), posting, len(docs))
            check(np.array_equal(calls, ws), 'Work drift')
            s = dot + LEX * scores['bm25']
            reports[key] = dict(**report(s, docs, rows), new=impact(s, scores['F'], rows),
                                zero_c=float((c[a > 0] == 0).mean()))
            measured[key] = measure(s, rows)
            print(key, 'done', flush=True)
        measured[arm] = np.mean([measured[arm + str(seed)] for seed in SEEDS], axis=0)
    ordinary = measured['F'][:, 2] > 0
    diffs = {name: contrast(measured['E'], measured[name], rows, ordinary)
             for name in ('P', 'M', 'F', 'H', 'dense', 'dense_bm25')}
    np.savez(out / 'metrics.npz', **measured)
    ratios = {name: measured[name].mean(0).tolist() for name in measured}
    save(out / 'summary.json', dict(arms=ratios, vs=diffs, details=reports, sizes=sizes,
                                    ordinary=int(ordinary.sum()), visits=stats(wl + ws),
                                    lexical=stats(wl), semantic=stats(ws),
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
