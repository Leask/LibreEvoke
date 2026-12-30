"""Fit-only forensic replay of j23. No new heads, tuning or checkpoint choice."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from l4_abstain import (alignment, backbone, compile_gate, gate, labels,
                        teaching)
from l4_axis import calibration, panel, routes
from l4_axis_fit import SEEDS, mean_context, walk
from l4_decide import ROUTE, fit_heads, slates
from l4_kp_eval import frozen
from l4_response import blocks
from l4_response_fit import enable
from l4_run import ROOT, check, save, verify
from l4_score import array_digest


def replay(feats, original, x, y, rows, targets, seed, reference):
    model = gate(seed, 'cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    i, j, target, weight = targets
    slots, mask = alignment(rows, x, y, i, j)
    ix, where, valid, label, w = [torch.as_tensor(a, device='cuda')
                                  for a in (i, slots, mask, target, weight)]
    valid = (valid * (original[0][ix] * original[1].flatten()[where] > 0)).double()
    result = []
    for step in range(81):
        opt.zero_grad(set_to_none=True)
        q, d = [(.5 + blocks(head, f).squeeze(-1)).clamp(0., 1.)
                for head, f in zip(model, feats[:2], strict=True)]
        u, raw = original[0] * q, original[1] * d
        c = raw.round().detach() + (raw - raw.detach())
        terms = u[ix].double() * c.flatten()[where].double() * valid
        pred = terms.sum(1) / 127.
        loss = (w * (pred - label).square()).sum()
        loss.backward()
        norm = nnorm(model)
        result.append(dict(step=step, loss=float(loss.detach()), norm=norm,
                           query=int(torch.count_nonzero(u)), document=int(torch.count_nonzero(c)),
                           live=int(torch.count_nonzero((label > 0) & (pred > 0))),
                           q_grad=int(((q > 0) & (q < 1)).sum()),
                           d_grad=int(((d > 0) & (d < 1)).sum())))
        if step < 80:
            opt.step()
    check([result[k]['loss'] for k in (0, 80)] == reference['loss']
          and array_digest(*compile_gate(model, feats, original)) == reference['signature'],
          'Non-identical replay')
    return result


def nnorm(model):
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))


def describe(a):
    return dict(n=len(a), mean=float(a.mean()), above_half=int((a > .5).sum()),
                quantiles=np.quantile(a, [.1, .5, .9]).tolist())


def main(out, name, pin):
    enable()
    trained = verify(ROOT / 'runs' / name, pin)
    info = json.loads((trained / 'summary.json').read_text())
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    teacher = teaching('j22', info['teacher'], base)
    idf, unit = calibration('j18', ROUTE)
    x, y, signs, _, work = routes(q, d, rows, idf)
    data = q, d, x, y, signs, mean_context(q)
    src, records = fit_heads()
    changes = []
    for seed in SEEDS:
        _, _, u, c = backbone(src, records, seed, data, False, True)
        changes.append(walk(x, y, u, c, unit, work))
    known, risk = slates(rows, base, np.stack(changes))
    summary, traces = {}, {}
    for arm in ('E', 'W'):
        targets = labels(rows, base, unit, risk, teacher, arm, SEEDS[0])
        for seed in SEEDS:
            key = f'{arm}{seed}'
            features, original, _, _ = backbone(src, records, seed, data, False, True)
            r = replay(features, original, x, y, rows, targets, seed, info['heads'][key])
            traces[key] = r
            summary[key] = dict(last=r[-1], zero=next((v['step'] for v in r if v['norm'] == 0), None),
                                inactive=next((v['step'] for v in r if not v['live']), None),
                                lower_than_final=sum(v['loss'] < r[-1]['loss'] for v in r))
    i, j, human, _ = targets
    want = human > 0
    a, b = teacher[i[want], j[want]], teacher[i[want] + 1 - 2 * (i[want] % 3), j[want]]
    teacher_stats = dict(relative=describe(expit(a - b)), absolute=describe(expit(a)),
                         combined=describe(expit(a - b) * expit(a)))
    for k, items in [('known', known), ('unjudged', risk)]:
        z = np.array([teacher[i:i + 2, j] for i, j in items])
        teacher_stats[k] = describe(expit(z.max(1)))
    save(out / 'trace.json', traces)
    save(out / 'summary.json', dict(teacher=teacher_stats, replay=summary, origin=pin))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
