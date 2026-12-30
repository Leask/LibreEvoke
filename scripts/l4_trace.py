"""L4.1t attribution readback. No optimization or new supervision."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_credit import ARMS, SEEDS
from l4_encode import ROOT, check, save, supply, verify
from l4_eval import read_heads
from l4_judge import interval
from l4_score import (LEX, bindings, encoded, lexical, ranks, semantic,
                      traverse)
from l4_wikiqa import stable


def attribute(q, d, labels, w, scores):
    pieces = np.zeros((len(labels), 5))
    coverage = 0
    for i, row in enumerate(labels):
        contrasts = []
        for k, mark in row['marks'].items():
            if set(mark['labels']) != {0, 1}:
                continue
            j = int(k)
            mat = bindings(q, d, i, j, mark)
            initial = mat @ q['weights'][i].astype(float)
            if min(initial[:2]) <= 0:
                continue
            other, answer, unassigned = mat @ w[i].astype(float)
            total = answer + other + unassigned
            check(abs(total - scores[i, j]) < 1e-12 and min(other, answer) > 0,
                  'Unaccounted score')
            contrasts.append([answer, other, unassigned, total, answer / (answer + other)])
        if contrasts:
            coverage += 1
            pieces[i] = np.mean(contrasts, axis=0)
    return pieces, coverage


def crossings(before, after, panel):
    """Count passers in the new top ten when a known positive loses rank."""
    transitions = np.zeros((len(panel), 4), int)
    for i, (old, new, row) in enumerate(zip(before, after, panel, strict=True)):
        a, b = [np.argsort(-x, kind='stable') for x in (old, new)]
        rank_a, rank_b = a.argsort(), b.argsort()
        good = {int(k) for k, m in row['marks'].items() if max(m['labels'])}
        bad = set(map(int, row['marks'])) - good
        for j in good:
            for index, (r, s, order) in enumerate([(rank_a, rank_b, b), (rank_b, rank_a, a)]):
                if r[j] >= 10 or r[j] >= s[j]:
                    continue
                for k in order[:min(10, s[j])]:
                    if k not in good and r[k] > r[j]:
                        transitions[i, 2 * index + int(k not in bad)] += 1
    return transitions


def trace(docs, d, panel, q, versions, reference=None):
    bm, _ = traverse(*lexical([x['query'] for x in panel], docs))
    ds = semantic(d)
    sae, ref_work = traverse(semantic(q), ds)
    old = sae + LEX * bm
    base, coverage = attribute(q, d, panel, q['weights'], sae)
    data, movement, summary = {}, {}, {}
    for name, w in versions.items():
        check(np.array_equal(w > 0, q['weights'] > 0)
              and np.array_equal(w.sum(1, dtype=float), q['weights'].sum(1, dtype=float)),
              'Trace support')
        sem, work = traverse(semantic(dict(q, weights=w)), ds)
        check(np.array_equal(ref_work, work), 'Budget changed')
        scores = sem + LEX * bm
        if reference is not None:
            check(np.array_equal(reference[name], ranks(scores, panel)), 'Metric drift')
        scored, n = attribute(q, d, panel, w, sem)
        check(n == coverage, 'Coverage drift')
        data[name] = scored - base
        movement[name] = crossings(old, scores, panel).sum(0)
    averages = {}
    for arm in ARMS:
        names = [f'{seed}-{arm}' for seed in SEEDS]
        averages[arm] = np.mean([data[k] for k in names], axis=0)
        summary[arm] = dict(mean=averages[arm].mean(0).tolist(),
                            crossings=[movement[k].tolist() for k in names])
    diffs = {}
    for arm in ('P', 'H'):
        diff = averages['E'] - averages[arm]
        diffs[arm] = dict(answer=interval(diff[:, 0]), total=interval(diff[:, 3]))
    return dict(n=len(panel), coverage=coverage, arms=summary, delta=diffs)


def main(out, corpus, cp, teacher_panel, pp, trained, tp, evaluation, ep):
    data = supply()
    docs = json.loads((data / 'docs.json').read_text())
    d = encoded(verify(ROOT / 'runs' / corpus, cp), 'document', docs)
    fit = json.loads((data / 'train.json').read_text())
    null = json.loads((data / 'null.json').read_text())
    q = encoded(verify(ROOT / 'runs' / teacher_panel, pp), 'query',
                [r['query'] for r in fit + null])
    q = {k: a[:len(fit)] for k, a in q.items()}
    heads = verify(ROOT / 'runs' / trained, tp)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    versions, _ = read_heads(heads, q)
    summary = json.loads((heads / 'summary.json').read_text())['arms']
    for name, values in versions.items():
        orig = q['weights'].astype(float)
        turnover = float(((np.abs(values - orig).sum(1) / orig.sum(1)) / 2).mean())
        check(abs(summary[name]['turnover'] - turnover) < 1e-12, 'Head replay')
    result = dict(train=trace(docs, d, fit, q, versions))
    src = verify(ROOT / 'runs' / evaluation, ep)
    panel = json.loads((data / 'dev.json').read_text())
    with (np.load(src / 'query-0000.npz', allow_pickle=False) as codes,
          np.load(src / 'metrics.npz', allow_pickle=False) as metrics,
          np.load(src / 'weights.npz', allow_pickle=False) as changed):
        result['dev'] = trace(docs, d, panel, dict(codes), dict(changed), dict(metrics))
    save(out / 'summary.json', result)
    print(stable(result))


if __name__ == '__main__':
    with torch.inference_mode():
        main(Path(sys.argv[1]), *sys.argv[2:])
