"""Post-hoc CPU replay on L1.0 original text. Score candidates from their own rows."""

from collections import defaultdict
import gc
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from l1_delta import original_data, restored
from l1_encode import check, digest, write_json
from l1_rank import N, panels
from l11_evaluate import budget
from l11_metrics import cut, interval, macro
from ng88_math import prune, score, stable_top


def metric(ids, gold):
    hits = np.isin(ids, gold)
    discount = 1. / np.log2(np.arange(2, 12))
    ideal = discount[:len(gold)].sum()
    return np.array([discount @ hits[:10] / ideal, hits[:10].sum() / len(gold),
                     hits.sum() / len(gold)])


def recheck(matrix, q, ids):
    rows = matrix[ids]
    values = (rows.astype(np.float64) @ q.astype(np.float64).T).toarray().ravel()
    return ids[np.lexsort((ids, -values))], values, rows.nnz


def replay(root):
    run = root / 'run'
    args = SimpleNamespace(input=root / 'input', original=run / 'original-v2',
                           output=run / 'delta-v1', prefix=run / 'enc-v1')
    questions, _, val = panels(args.input)
    changes = original_data(args.original)
    q = prune(restored(args, changes, 'slideon', 'query', len(questions)), 64)[val]
    raw = restored(args, changes, 'slideon', 'document', N)
    docs = prune(raw, 384)
    del raw
    gc.collect()
    matrix = docs.tocsc()
    domains = np.array([questions[i]['subset'] for i in val])
    panel = json.loads(Path('data/panel.json').read_text())
    ids = [r['id'] for r in panel['document'] if r['split'] == 'fit']
    check(len(set(ids)) == 5962, 'wrong DF reference')
    arms = dict(full=q, gap=budget(q, docs[ids], variance=True), half=cut(q, 32))
    costs, measurements, hit_counts = defaultdict(list), defaultdict(list), defaultdict(list)
    exact_error = 0.
    print('corpus', docs.shape, docs.nnz, 'queries', q.shape, 'fit rows', len(ids), flush=True)
    for i, row in enumerate(val):
        gold = questions[row]['positives']
        full_query = q[i]
        order = list(arms)
        heads = {}
        # Rotate order to avoid systematically timing one arm cold.
        for name in order[i % 3:] + order[:i % 3]:
            short = arms[name][i]
            start = time.perf_counter_ns()
            values, scanned = score(matrix, short)
            head = np.asarray(stable_top(values, 100))
            mid = time.perf_counter_ns()
            if name == 'full':
                oracle = values
                final = head
                touched = 0
                end = mid
            else:
                final, scores, touched = recheck(docs, full_query, head)
                end = time.perf_counter_ns()
                heads[name] = (head, scores, final)
                measurements[name + '_only'].append(metric(head, gold))
            costs[name].append((scanned, touched, (mid - start) / 1.e6, (end - start) / 1.e6))
            measurements[name].append(metric(final, gold))
        reference = np.asarray(stable_top(oracle, 100))
        for name, (head, scores, final) in heads.items():
            exact_error = max(exact_error, float(np.max(np.abs(scores - oracle[head]))))
            hit_counts[name].append([int(np.array_equal(final[:10], reference[:10])),
                                     len(set(head) & set(reference)) / 100.])
        if (i + 1) % 256 == 0:
            print(i + 1, 'max delta', exact_error, flush=True)
    check(exact_error < 1.e-8, 'CSR scores disagree with CSC')
    ref = np.array(measurements['full'])
    check(np.allclose(ref.mean(0), [.83140, .89816, .96113], atol=.00001, rtol=0.),
          'L1.0 baseline changed')
    report = dict(queries=len(val), documents=N, postings=docs.nnz, max_error=exact_error,
                  script=digest(Path(__file__)), panel=digest(Path('data/panel.json')),
                  arms={})
    for name, observed in measurements.items():
        values = np.array(observed)
        arm = name.split('_')[0]
        work = np.array(costs[arm])
        score_delta = values[:, 0] - ref[:, 0]
        time_ms = work[:, 2 if name.endswith('_only') else 3]
        stats = dict(metrics=values.mean(0).tolist(), delta=macro(score_delta, domains),
                     ci=interval(score_delta, domains), df=float(work[:, 0].mean()),
                     forward=0. if name.endswith('_only') else float(work[:, 1].mean()),
                     p95_df=float(np.percentile(work[:, 0], 95)),
                     cpu_ms=np.percentile(time_ms, [50, 95]).tolist(),
                     wins=int((score_delta > 1.e-8).sum()), losses=int((score_delta < -1.e-8).sum()),
                     domains={str(k): float(score_delta[domains == k].mean())
                              for k in np.unique(domains)})
        if name in hit_counts:
            stats['exact_head_and_overlap'] = np.mean(hit_counts[name], axis=0).tolist()
        report['arms'][name] = stats
    write_json(Path('results/full.json'), report)
    np.savez_compressed('results/full.npz', domains=domains, ids=val, **measurements,
                        **{'cost_' + k: v for k, v in costs.items()})


if __name__ == '__main__':
    replay(Path('..'))
