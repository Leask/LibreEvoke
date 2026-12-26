"""Read-only model audit; recompute ESCI rankings from the raw judged pools."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from l1_encode import check, digest, write_json
from l13_data import DATA, OUT, SHA, assignment, group
from l13_scores import SEEDS, read
from l13_eval import bootstrap

DECAY = 1. / np.log2(np.arange(2., 12.))


def score(relevance, ideal):
    y = relevance[:, :10]
    return (y @ DECAY) / np.maximum(ideal, 1.e-10)


def rank(scores, ids):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(ids[i])))


def original():
    path = DATA / 'shopping_queries_dataset_examples.parquet'
    check(digest(path) == SHA['examples'], 'Source mismatch')
    source = pq.read_table(path, columns=['query_id', 'query', 'product_id', 'esci_label'],
                           filters=[('small_version', '=', 1), ('product_locale', '=', 'us'),
                                    ('split', '=', 'train')])
    pools, keys, seen, catalog = {}, {}, set(), set()
    for qid, text, product, grade in zip(*(a.to_pylist() for a in source.columns)):
        if qid not in keys:
            keys[qid] = group(text)
        split, _ = assignment(keys[qid])
        catalog.add(product)
        if split < 7:
            seen.add(product)
        elif split > 7:
            pools.setdefault(qid, {})[product] = dict(E=1., S=.1, C=.01, I=0.)[grade]
    codes = {pid: i for i, pid in enumerate(sorted(catalog))}
    return [(keys[i], [codes[p] for p in sorted(pools[i])],
             np.array([pools[i][p] for p in sorted(pools[i])]),
             len(seen.intersection(pools[i]))) for i in sorted(pools)]


def crosscheck(lock, rows, src, saved):
    size = len(rows)
    check(size == len(src['keys']), 'Pool size')
    ideal, overlap = np.zeros(size), np.zeros(size)
    initial, baseline = np.zeros((2, size, 20))
    for i, (key, ids, gains, common) in enumerate(rows):
        a, b = src['ptr'][i:i + 2]
        check(src['keys'][i] == key and np.array_equal(ids, src['ids'][a:b]), 'Identity')
        check(np.array_equal(gains, src['gains'][a:b]), 'Judgment alignment')
        overlap[i] = common
        ideal[i] = sum(w * g for w, g in zip(DECAY, sorted(gains, reverse=True)))
        s, l = [src[k][a:b] for k in ('semantic', 'bm')]
        s, l = [(v - v.mean()) / max(v.std(), 1.e-6) for v in (s, l)]
        base = s + .2 * l
        idx = rank(base, ids)[:20]
        n = len(idx)
        check(np.array_equal(np.array(ids)[idx], saved['ids'][i, :n]), 'Order')
        initial[i, :n] = gains[idx]
        mix = lock['mix']
        combined = (1 - mix) * s + mix * l if mix != 1 / 6 else base
        perm = rank(combined[idx], np.array(ids)[idx])
        baseline[i, :n] = gains[idx][perm]
    valid = ideal > 0
    check(np.array_equal(valid, saved['valid']), 'Validity')
    fixed, base = score(baseline, ideal), score(initial, ideal)
    check(np.allclose(fixed, saved['fixed'][:, 0])
          and np.allclose(base, saved['base'][:, 0]), 'Control means')
    changes, learned, random_margin = [], [], []
    for seed in SEEDS:
        proposal = saved[f'proposal_{seed}']
        pred = saved[f'pred_{seed}']
        take = pred[:, 0] > lock['risk'] * pred[:, 1]
        gate_order = np.where(take[:, None], proposal, np.arange(20))
        check(np.array_equal(gate_order, saved[f'order_{seed}']), 'Gate decision')
        policy = score(np.take_along_axis(initial, gate_order, 1), ideal)
        check(np.allclose(policy, saved[f'gate_{seed}'][:, 0]), 'Policy scores')
        always = score(np.take_along_axis(initial, proposal, 1), ideal)
        comparator = fixed if lock['comparator'] == 'fixed' else always
        changes.append(policy - comparator)
        learned.append(always - fixed)
        random_margin.append(policy - (base + take[valid].mean() * (always - base)))
    change = np.mean(changes, 0)
    out = {}
    for k, condition in [('unseen', overlap == 0), ('shared', overlap > 0), ('all', valid)]:
        sample = valid & condition
        if sample.any():
            out[k] = dict(n=int(sample.sum()), gain=float(change[sample].mean()),
                          always_vs_fixed=float(np.mean(learned, 0)[sample].mean()))
    out['discrimination'] = float(np.mean(random_margin, 0)[valid].mean())
    return out, np.mean(learned, 0)


def main():
    audit = json.loads((OUT / 'audit.json').read_text())
    check(audit['lock'] == digest(OUT / 'lock.json'), 'Lock changed')
    lock = json.loads((OUT / 'lock.json').read_text())
    hold = read('hold')
    with np.load(DATA / 'hold.npz') as f, np.load(OUT / 'hold-audit.npz') as g:
        stats, learned = crosscheck(lock, original(), dict(f), dict(g))
    ref = audit['results']['hold']
    check(abs(stats['all']['gain'] - ref['vs_static']['gain']) < 1.e-8
          and abs(stats['discrimination'] - ref['vs_random']['gain']) < 1.e-8,
          'Wrong comparison')
    stats['always_vs_fixed_ci'] = bootstrap(hold, learned)
    stats['check'] = digest(Path(__file__))
    write_json(OUT / 'verified.json', stats)
    print(stats)


if __name__ == '__main__':
    main()
