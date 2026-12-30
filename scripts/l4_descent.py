"""Post-mortem: change only the fit optimizer, never the posting amplitude."""

import json
from pathlib import Path
import sys

import torch
from torch.nn.utils import clip_grad_norm_

from l4_abstain import alignment, encoded_gate, gate, main
from l4_run import check, save


def minimize(model, evaluate, steps, live):
    """Accept only actual decrease, including the effect of int8 rounding."""
    params = list(model.parameters())
    losses, attempts = [], []
    for step in range(steps + 1):
        model.zero_grad(set_to_none=True)
        loss, pred = evaluate()
        value = float(loss.detach())
        check(torch.isfinite(loss) and (not losses or value < losses[-1]), 'Descent')
        losses.append(value)
        if step == steps:
            break
        loss.backward()
        norm = float(clip_grad_norm_(params, float('inf'), error_if_nonfinite=True))
        if norm == 0:
            break
        with torch.no_grad():
            before = [p.clone() for p in params]
            for k in range(12):
                distance = .5 ** k
                for p, old in zip(params, before, strict=True):
                    p.copy_(old).add_(p.grad, alpha=-distance / norm)
                candidate, adjustment = evaluate()
                actual = float(candidate)
                if (actual < value and actual <= value - 1e-4 * distance * norm
                        and live(adjustment)):
                    attempts.append(k + 1)
                    break
            else:
                for p, old in zip(params, before, strict=True):
                    p.copy_(old)
                attempts.append(12)
                break
    return pred.detach(), losses, attempts


def descent(features, original, x, y, rows, targets, seed, steps=80):
    device = features[0].device
    model = gate(seed, device)
    qi, di, target, weight = targets
    slots, mask = alignment(rows, x, y, qi, di)
    ix, where, active, label, w = [torch.as_tensor(t, device=device)
                                  for t in (qi, slots, mask, target, weight)]
    valid = (active * (original[0][ix] * original[1].flatten()[where] > 0)).double()

    def evaluate():
        u, c = encoded_gate(model, features, original)
        impact = u[ix].double() * c.flatten()[where].double() * valid
        delta = impact.sum(1) / 127.
        return (w * (delta - label).square()).sum(), delta

    pred, losses, trials = minimize(model, evaluate, steps, lambda v: (v[label > 0] > 0).any())
    empty = float((w * label.square()).sum())
    record = dict(empty=empty, trace=losses, trials=trials, active=int((pred[label > 0] > 0).sum()))
    return model, record, pred.cpu().numpy()


def admission(heads):
    qualified = []
    for key, item in heads.items():
        loss = item['loss']
        if key[0] in ('E', 'W'):
            qualified.append(loss['trace'][-1] < loss['empty'] and loss['active'] > 0)
    return len(qualified) == 6 and all(qualified)


def run(out, name, pin):
    main(out, name, pin, trainer=descent)
    info = json.loads((out / 'summary.json').read_text())
    save(out / 'eligibility.json', dict(admitted=admission(info['heads'])))


if __name__ == '__main__':
    run(Path(sys.argv[1]), *sys.argv[2:])
