"""Fit the L4.3 document encoder on explicit, within-topic judgments only."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_kp_eval import frozen, load, measure, switches_won
from l4_response import (SEEDS, blocks, features, index, judge_links, new_model,
                         pairs, quantize, ranks, walk)
from l4_run import ROOT, check, save, verify
from l4_score import LEX, array_digest


def enable():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'GPU0')


def teach(name, pin, scores):
    src = verify(ROOT / 'runs' / name, pin)
    info = json.loads((src / 'summary.json').read_text())
    check(info['allow_switch'] and info['unrotated'] == 0, 'Teacher gate')
    with np.load(src / 'judgments.npz', allow_pickle=False) as f:
        judge = f['scores']
    check(judge.shape == (3, *scores.shape), 'Teacher panel')
    return judge


def fit(model, x, w, u, links, bm, target, device, steps=40, auxiliary=None):
    def tensor(values):
        return torch.as_tensor(values, device=device)

    qi, di, slots, scale = links
    k = tensor(slots)
    slope = .20 * tensor(u[qi]) / 127
    scale = tensor(scale).double()
    lex = tensor(LEX * bm[qi, di])
    high, low, weight, temp = map(tensor, target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    active = (w > 0).float()
    trace = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        h = blocks(model, x)
        a, c, raw = quantize(h, w)
        sim = scale * a.flatten()[k] * (1 + slope * c.flatten()[k])
        predicted = sim.sum(1) + lex
        penalty = (raw.square().sum(-1) * active).sum() / active.sum()
        loss = (weight * torch.nn.functional.softplus(
            (predicted[low] - predicted[high]) / temp)).sum() + .01 * penalty
        if auxiliary is not None:
            loss = loss + auxiliary(predicted)
        if step == 0 or step == steps:
            trace.append(float(loss.detach()))
        if step == 0:
            original = (scale * w.flatten()[k]).sum(1) + lex
            check(torch.equal(original, predicted), 'Initial response')
        if step < steps:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    return (a.detach().cpu().numpy().astype(np.float16), c.detach().cpu().numpy().astype(np.int8),
            predicted.detach().cpu().numpy(), trace)


def smoke(q, d, rows, scores, work):
    part = {k: v[:32] for k, v in q.items()}
    a = d['weights']
    c = np.zeros_like(a, np.int8)
    pred, w = walk(part, ranks(part, 'E', SEEDS[0]), index(d, a, c), len(a))
    check(np.array_equal(pred, scores['sae'][:32]) and np.array_equal(w, work[:32]), 'Walk')
    i, j, slots, scale = judge_links(rows[:32], part, d)
    judge = (scale.astype(float) * a.ravel()[slots]).sum(1)
    check(np.allclose(pred[i, j], judge, atol=0, rtol=1e-14), 'Pair alignment')


def main(out, pins):
    enable()
    docs, rows, q, d = load(pins[:4])
    check(len(rows) == 137 and len(docs) == 3741 and not any(
        r['dev'] for r in docs + rows), 'Fit cohort')
    scores, _, work = frozen(docs, rows, q, d)
    smoke(q, d, rows, scores, work)
    teacher = teach(*pins[4:], scores['F'])
    links = judge_links(rows, q, d)
    human = pairs(rows, scores['F'])
    target = pairs(rows, scores['F'], teacher)
    check(np.array_equal(target[0], human[0]) and np.array_equal(target[1], human[1])
          and not np.array_equal(target[2], human[2]), 'Teacher emphasis')
    x = torch.as_tensor(features(d), device='cuda')
    w = torch.as_tensor(d['weights'], device='cuda', dtype=torch.float32)
    reports = {}
    for seed in SEEDS:
        for arm in ('E', 'P', 'M', 'H'):
            key = arm + str(seed)
            model = new_model(seed, 'cuda')
            u = ranks(q, arm, seed)
            a, c, judged, loss = fit(model, x, w, u, links, scores['bm25'],
                                     human if arm == 'H' else target, 'cuda')
            dot, measured = walk(q, u, index(d, a, c), len(a))
            combined = dot + LEX * scores['bm25']
            check(np.allclose(combined[links[0], links[1]], judged, rtol=2e-14, atol=0)
                  and np.array_equal(measured, work), 'Final replay')
            np.savez(out / (key + '.npz'), **{
                k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
            reports[key] = dict(loss=loss, metrics=measure(combined, rows).mean(0).tolist(),
                                flips=switches_won(combined, rows), fit=array_digest(a, c),
                                abs_slope=float(np.abs(c[a > 0]).mean()))
            print(key, 'done', flush=True)
    save(out / 'summary.json', dict(fit=reports, peak=torch.cuda.max_memory_allocated(),
                                    known_pairs=len(target[0]),
                                    teacher_tv=float(np.abs(target[2] - human[2]).sum() / 2)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
