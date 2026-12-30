"""Relative token-by-title supervision for a pooled sparse query model."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l2_metrics import delta

ARMS = ('Human', 'Score', 'Swap', 'Random', 'Span')


def center(m):
    if m.ndim == 1:
        return m - m.mean()
    if m.ndim != 2 or min(m.shape) < 2:
        raise ValueError('Need a token-title grid')
    return m - m.mean(0, keepdim=True) - m.mean(1, keepdim=True) + m.mean()


def cosine(x, y):
    if x.shape != y.shape:
        raise ValueError('Contrast shape')
    left, right = center(x).flatten(), center(y).flatten()
    return (left / left.norm().clamp_min(1.e-6)) @ (right / right.norm().clamp_min(1.e-6))


def pieces(logits, ids, gate, slots, docs, scale):
    """Exactly the top-k activations before the original max over tokens."""
    top = ids[slots]
    values = logits[slots].gather(1, top).float().relu() * gate[top].float().relu()
    return (values.unsqueeze(0) * docs[:, top]).sum(2).T / scale


def objective(arm, scores, semantic, y, full, partial, target, perm):
    if arm not in ARMS:
        raise ValueError('Unknown control')
    i, j = torch.where(y[:, None] > y)
    human = softplus(scores[j] - scores[i]).mean()
    if target is None or arm == 'Human':
        return human
    if arm == 'Score':
        aux = cosine(semantic, full)
    else:
        rhs = target
        if arm == 'Random':
            rhs = target[perm]
        if arm == 'Swap':
            rhs = -target
        aux = cosine(partial, rhs)
    return human + .5 * (1. - aux)


def assess(table, fit, work, empty):
    if set(table) != {'zero', 'Weight', *ARMS} or set(fit) != {'Weight', *ARMS}:
        raise ValueError('Missing control')
    effects = {}
    for k, values in table.items():
        if k == 'Span':
            continue
        effects[k] = {}
        for label, x, y in zip(('known', 'ndcg', 'strict'), table['Span'], values, strict=True):
            if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
                raise ValueError('Different denominator')
            keep = ~np.isnan(x)
            effects[k][label] = delta(x[keep], y[keep])
    w = work['Weight']
    s = work['Span']
    gain = effects['Weight']['ndcg']
    checks = dict(
        learning=fit['Span'] - max(fit['Random'], fit['Swap']) >= .01,
        advantage=gain['mean'] >= .001 and gain['ci'][0] > 0.,
        controls=min(v['ndcg']['mean'] for v in effects.values()) > 0.,
        retain=min(effects[k][m]['mean'] for k in ('Weight', 'zero') for m in ('known', 'strict')) >= -.002,
        cost=s['count'] == w['count'] and empty['Span'] == 0 and
        all(s[m] <= 1.02 * w[m] for m in ('mean', 'p95')))
    return dict(checks=checks, effects=effects, advance=all(checks.values()))
