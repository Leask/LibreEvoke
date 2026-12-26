"""Post-calibration diagnostic: fixed 100 candidates, no additional fitting."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import check, digest, write_json
from l11_evaluate import budget, restore, sae, summarize
from l11_metrics import Panel, SEEDS, interval, macro, metrics, top, unit, work
from l11_models import DK, QK


def cascade(first, second, gold, reference):
    """Stable rerank only within first-stage IDs. No replacement from outside."""
    ids = top(first)
    ids.sort(axis=1)
    local = np.take_along_axis(second, ids, axis=1)
    result = np.full_like(second, np.finfo(second.dtype).min)
    np.put_along_axis(result, ids, local, axis=1)
    scores = metrics(result, gold, reference)
    hits = np.take_along_axis(gold, ids, axis=1)
    ideal = np.log2(np.arange(2, 12)) ** -1
    dcg = np.r_[0., ideal.cumsum()]
    scores['ceiling'] = dcg[hits.sum(1).clip(max=10)] / dcg[gold.sum(1).clip(max=10)]
    scores['any'] = hits.any(1).astype(float)
    check(np.array_equal(scores['r100'], hits.sum(1) / gold.sum(1)), 'changed candidates')
    return scores


def run(panel, fit, split, train):
    idx = panel.ids(split)
    domains = panel.domain[idx]
    gold = panel.gold[idx]
    q, d = panel.vectors('9B')
    q = q[idx]
    full = q @ d.T
    reference = top(full, 10)
    sq, sd = panel.vectors('slideon')
    sq = sq[idx]
    rough = budget(sq, fit, variance=True)
    pre = (rough @ sd.T).toarray()
    slide = (sq @ sd.T).toarray()
    rows = defaultdict(list)
    for key, score in [('slide', slide), ('dense', full), ('gap', pre)]:
        rows[key].append(cascade(score, score, gold, reference))
    rows['gap-slide'].append(cascade(pre, slide, gold, reference))
    rows['gap-dense'].append(cascade(pre, full, gold, reference))
    # Full score matrices here are a quality simulation, not a latency benchmark.
    rerank = {'full': full}
    for dim in (256, 1024):
        cached = unit(d[:, :dim]).astype('f2').astype('f')
        rerank[str(dim)] = unit(q[:, :dim]) @ cached.T
    for seed in SEEDS:
        model = restore(train / str(seed), 'recon', 'cpu')
        coarse = (sae(model, q, QK) @ sae(model, d, DK).T).toarray()
        rows['recon'].append(cascade(coarse, coarse, gold, reference))
        for suffix, scores in rerank.items():
            rows['recon-' + suffix].append(cascade(coarse, scores, gold, reference))
    values, report = {}, {}
    for name, data in rows.items():
        for item in data:
            item['work'] = work(rough, sd) if name.startswith('gap') else np.zeros(len(idx))
        values[name], report[name] = summarize(data, domains)
        del report[name]['work'], report[name]['p95_work']
    for name, entry in report.items():
        for ref in ('slide', 'dense', 'recon', 'gap'):
            diff = values[name]['ndcg'] - values[ref]['ndcg']
            entry['vs_' + ref] = dict(delta=macro(diff, domains), ci=interval(diff, domains))
    report['cost'] = dict(full=float(work(sq, sd).mean()), first=float(work(rough, sd).mean()),
                          omitted_probe_bound=float(100 * (sq.nnz - rough.nnz) / len(idx)))
    return report


if __name__ == '__main__':
    torch.set_num_threads(4)
    out = Path('results')
    train = Path('train')
    locked = json.loads((out / 'done.json').read_text())
    check(digest(out / 'selection.json') == locked['selection'], 'changed selection')
    check(digest(Path('data/fresh.json')) == locked['transfer'], 'changed transfer set')
    base = Panel('panel')
    fit = base.vectors('slideon')[1][base.ids('fit', docs=True)]
    for part, source in [('dev', base), ('transfer', Panel('fresh'))]:
        write_json(out / f'cascade-{part}.json', run(source, fit, part, train))
        print('completed', part)
