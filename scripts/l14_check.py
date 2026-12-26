"""Independent grade and ranking replay, with exploratory paired decompositions."""

import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from l1_encode import check, digest, write_json
from l14_data import DATA, OUT, US, base, bounds, inputs, raw


def grade_map(db):
    qids = [db['qid'][i] for i in bounds('eval')]
    pairs = pq.read_table(raw('examples'), columns=['query_id', 'product_id', 'esci_label'],
                          filters=US + [('split', '=', 'test'), ('query_id', 'in', qids)])
    weight = {'E': 1., 'S': .1, 'C': .01, 'I': 0.}
    return {(q, p): weight[g] for q, p, g in zip(*(c.to_pylist() for c in pairs.columns))}


def resample(diff):
    rng = np.random.default_rng(1404)
    samples = [rng.choice(diff, size=(100, len(diff))).mean(1) for _ in range(40)]
    return np.quantile(np.concatenate(samples), [.025, .975]).tolist()


def replay(db, data, y, scores):
    discounts = 1. / np.log2(np.arange(2., 12.))
    impacts, values = [], []
    for idx, i in enumerate(bounds('eval')):
        labels = {pid: y[db['qid'][i], db['pids'][pid]] for pid in db['docs'][i]}
        pool = [int(k) for k in data['ids'][idx] if k >= 0]
        check(len(set(pool)) == len(pool) and set(pool) <= labels.keys(), 'Pool')
        ideal = sum(a * b for a, b in zip(discounts, sorted(labels.values(), reverse=True)))
        positives = sum(v > 0 for v in labels.values())
        if not positives:
            continue

        def rank(row):
            return sorted(range(len(pool)), key=lambda j: (-float(row[j]), pool[j]))

        def metrics(row):
            gain = [labels[pool[j]] for j in rank(row)[:10]]
            return [sum(w * g for w, g in zip(discounts, gain)) / ideal,
                    sum(g > 0 for g in gain) / positives]

        values.append({name: np.mean([metrics(a[idx]) for a in group], axis=0)
                       for name, group in scores.items()})
        impacts.append(any(c.isdigit() for c in db['q'][i]))
    return {name: np.stack([v[name] for v in values]) for name in scores}, np.array(impacts)


def cost():
    import torch
    from l13_train import net, preferences
    from l14_rank import view

    torch.set_num_threads(1)
    ds = base('eval')
    with np.load(DATA / 'eval-features.npz') as f:
        ds.update(t=f['t'], xtra=f['x'], a=f['a'])
    x = torch.from_numpy(view(ds, 'XA'))
    b = torch.from_numpy(ds['start'])
    model = net(x.shape[-1], False)
    model.load_state_dict(torch.load('states/XA-41.pt', weights_only=True, map_location='cpu'))
    elapsed = []
    with torch.inference_mode():
        preferences(model, x[:1], b[:1])
        for i in range(512):
            start = time.perf_counter_ns()
            preferences(model, x[i], b[i])
            elapsed.append((time.perf_counter_ns() - start) / 1000)
    return np.percentile(elapsed, [50, 95]).tolist()


def verify_metrics():
    losses = json.loads((OUT / 'train.json').read_text())['losses']
    archives = list(Path('cache/clearml/offline').glob('offline-*.zip'))
    if not archives:
        return 0
    with ZipFile(archives[0]) as z:
        check(z.testzip() is None, 'ClearML archive')
        events = [v for line in z.read('metrics.jsonl').splitlines() for v in json.loads(line)]
        keys = {(v['metric'] + '-' + v['variant'], v['iter']): v['value'] for v in events}
        check(keys == {(k, i): v for k, t in losses.items() for i, v in enumerate(t)},
              'Trace mismatch')
        return len(keys)


def main():
    report = json.loads((OUT / 'audit.json').read_text())
    check(report['predictions'] == digest(OUT / 'predictions.npz'), 'Predictions')
    with np.load(OUT / 'predictions.npz') as f:
        scores = dict(f)
    data = base('eval')
    check(np.array_equal(scores.pop('ids'), data['ids']), 'IDs')
    db = inputs()
    values, nums = replay(db, data, grade_map(db), scores)
    check(len(nums) == report['included'], 'Exclusions')
    for name, v in values.items():
        check(np.allclose(v.mean(0), report['rows'][name]['metrics'], atol=1.e-10, rtol=0),
              'Metric mismatch: ' + name)
    comparisons = {}
    for target, ref in [('T', 'S'), ('X', 'T'), ('A', 'S'), ('XA', 'X'),
                        ('XA', 'S'), ('qwen', 'XA')]:
        delta = (values[target] - values[ref])[:, 0]
        comparisons[target + '-' + ref] = dict(
            mean=float(delta.mean()), ci=resample(delta), digits=float(delta[nums].mean()),
            no_digits=float(delta[~nums].mean()))
    result = dict(exploratory=comparisons, n_digits=int(nums.sum()),
                  offline=verify_metrics(), cpu_us=cost(), verified=list(values),
                  code=digest(Path(__file__)))
    write_json(OUT / 'cross.json', result)
    print(result)


if __name__ == '__main__':
    main()
