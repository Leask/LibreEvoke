"""Fit all preregistered models without reading any held ranking."""

from pathlib import Path
import sys

import numpy as np
import torch

from l4_kp_eval import frozen, measure
from l4_ps_gate import ARMS, SEEDS, code, inputs, model, objective, read, schedule, templates
from l4_ps_judge import cohort, pair_stats
from l4_response import judge_links
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest


def fit(net, tensors, compute, steps=80):
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        u, c = code(net, *tensors)
        loss, judged = compute(u, c)
        if step in (0, steps):
            trace.append(float(loss.detach()))
        if step == 0:
            check(not torch.count_nonzero(c), 'Nonzero start')
        if step == steps:
            break
        loss.backward()
        opt.step()
    check(np.isfinite(trace).all(), 'Invalid loss')
    return trace, judged.detach().cpu().numpy()


def main(out, name, pin):
    enable()
    docs, rows, q, d = cohort(name, pin)
    scores, _, work = frozen(docs, rows, q, d)
    links = judge_links(rows, q, d)
    qi, di = links[:2]
    check(len(qi) == 393 * 3, 'Fit observations')
    notes = {}
    for arm in ARMS:
        centroid = templates(q) if arm == 'T' else None
        tensors = inputs(q, d, centroid, 'cuda')
        for seed in SEEDS:
            net = model(seed, 'cuda')
            labels = schedule(rows, qi, di, scores['F'], arm, seed)
            compute = objective(scores, links, labels, d, 'cuda')
            trace, judged = fit(net, tensors, compute)
            result, u, c = read(net, tensors, q, d, scores, work)
            check(np.allclose(result[qi, di], judged, rtol=1e-12, atol=1e-15), 'Fit replay')
            key = f'{arm}{seed}'
            notes[key] = dict(loss=trace, directions=pair_stats(result, rows).mean(0).tolist(),
                              ndcg=measure(result, rows).reshape(-1, 3, 3)[:, :2, 0].mean().item(),
                              gates=array_digest(u, c))
            np.savez(out / f'{key}.npz', **{k: v.detach().cpu().numpy()
                                            for k, v in net.state_dict().items()})
            print(key, trace)
    np.save(out / 'template.npy', templates(q), allow_pickle=False)
    save(out / 'summary.json', dict(bank=pin, heads=notes, fit_docs=len(docs),
                                   F=pair_stats(scores['F'], rows).mean(0).tolist(),
                                   peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
