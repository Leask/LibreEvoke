"""Fit fold-specific scalar posting encoders, excluding whole topics."""

from pathlib import Path
import sys

import numpy as np
import torch

from l4_kp_eval import frozen, load
from l4_profile import objective, subset, supervision, targets
from l4_response import SEEDS, features, judge_links, new_model, pairs
from l4_response_fit import enable, fit, smoke
from l4_run import ROOT, check, save, verify
from l4_score import array_digest


def train(out, docs, rows, q, d, fold, judge):
    inside, which, items = subset(rows, fold, docs)
    qfit = {k: a[inside] for k, a in q.items()}
    dfit = {k: a[which] for k, a in d.items()}
    check(len({r['group'] for r in items}) == 12, 'Train split')
    scores, _, work = frozen([docs[j] for j in which], items, qfit, dfit)
    smoke(qfit, dfit, items, scores, work)
    links = judge_links(items, qfit, dfit)
    human = pairs(items, scores['F'])
    summary = targets(items, scores['F'], judge[np.ix_(inside, which)])
    check(np.array_equal(summary['refs'], scores['F'][links[0], links[1]]), 'Order')
    x = torch.as_tensor(features(dfit), device='cuda')
    w = torch.as_tensor(dfit['weights'], device='cuda', dtype=torch.float32)
    u = np.zeros_like(qfit['weights'], dtype=float)
    notes = {}
    for seed in SEEDS:
        values, note = supervision(items, summary, seed)
        notes[str(seed)] = note
        for arm in ('E', 'P', 'R', 'H'):
            model = new_model(seed, 'cuda')
            aux = None if arm == 'H' else objective(summary, values[arm], 'cuda')
            a, c, _, losses = fit(model, x, w, u, links, scores['bm25'], human,
                                  'cuda', auxiliary=aux)
            check(not c.any() and np.array_equal(a > 0, dfit['weights'] > 0), 'Support')
            key = f'{fold}-{arm}{seed}'
            note[arm] = dict(losses=losses, digest=array_digest(a))
            np.savez(out / (key + '.npz'), **{
                k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
        print(fold, seed, 'done', flush=True)
    return notes


def main(out, pins):
    enable()
    docs, rows, q, d = load(pins[:4])
    check(all(not x['dev'] for x in rows + docs), 'Fit only')
    src = verify(ROOT / 'runs' / pins[4], pins[5])
    with np.load(src / 'judgments.npz', allow_pickle=False) as f:
        judge = f['scores'][0]
    check(judge.shape == (137, 3741), 'Panel')
    reports = {str(i): train(out, docs, rows, q, d, i, judge) for i in range(4)}
    save(out / 'summary.json', dict(folds=reports, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
