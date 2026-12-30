"""Exact conditional likelihood of a fixed-size set of relevant items."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l1246_intervene import lists
from l1268_coordfit import FIELDS, SLOTS, blocks, design, fit, hybrid, rank
from l1271_nullmask import ARMS as OLD, assess, encode

SEED = 127401
LIMIT = 128
TOL = 1.e-4
ARMS = ('set', 'ridge', 'pair', 'flat', 'shuffle', 'raw', 'reflect', 'base', 'reverse')
COLUMNS = ('set', 'pair', 'flat', 'shuffle')


def conditional(s, e):
    """Reverse-mode differentiation of the log elementary symmetric sum."""
    b, n = s.shape
    k = e.sum(1)
    check(((k > 0) & (k < n)).all(), 'No contrast')
    width = int(k.max())
    dp = np.full((b, width + 1), -np.inf)
    dp[:, 0] = 0.
    take = []
    for i in range(n):
        h = min(i + 1, width)
        chosen = dp[:, :h] + s[:, i:i + 1]
        target = dp[:, 1:h + 1]
        np.logaddexp(target, chosen, out=target)
        take.append(np.exp(chosen - target))
    loss = dp[np.arange(b), k] - (e * s).sum(1)
    mass = np.zeros_like(dp)
    mass[np.arange(b), k] = 1.
    grad = np.empty_like(s)
    for i in reversed(range(n)):
        h = take[i].shape[1]
        part = mass[:, 1:h + 1] * take[i]
        grad[:, i] = part.sum(1) - e[:, i]
        mass[:, 1:h + 1] -= part
        mass[:, :h] += part
    scale = .5 * n / (k * (n - k))
    return loss * scale, grad * scale[:, None]


def pairwise(s, e):
    i, j, k = np.where(e[:, :, None] & ~e[:, None, :])
    n = e.sum(1)
    den = n[i] * (s.shape[1] - n[i])
    gap = s[i, k] - s[i, j]
    loss = np.bincount(i, np.logaddexp(0., gap) / den, minlength=len(s))
    grad = np.zeros_like(s)
    p = expit(gap) / den
    np.add.at(grad, (i, j), -p)
    np.add.at(grad, (i, k), p)
    return loss, grad


def features(rows, mix, bank):
    ids, w = rows['qi'], rows['qw'].astype(float)
    lex, scale, _ = mix
    docs = iter(lists(rows))
    groups = {}
    start = 0
    for ix, v, u in blocks(ids, w, bank):
        x = design(v, u, 'coord')
        for i, f in enumerate(x, ix.start):
            d, g = next(docs)
            end = start + len(g)
            mask = g == 3
            if 0 < mask.sum() < len(g):
                a = d @ f
                score = (d @ w[i])[:, None] + lex[start:end] * scale.mean(0)
                alt = np.random.default_rng([SEED, i]).permutation(mask)
                groups.setdefault(len(g), []).append((a - a.mean(0), score - score.mean(0), mask, alt))
            start = end
    check(start == len(lex) and len(groups), 'Feature alignment')
    return [tuple(np.stack(z) for z in zip(*group, strict=True)) for group in groups.values()]


def pack(groups):
    total = sum(len(x) for x, *_ in groups)
    norm = np.sqrt(sum(np.einsum('ijk,ijk->', x, x) / x.shape[1] for x, *_ in groups) / total)
    temp = np.sqrt(sum(np.square(s).mean((1, 2)).sum() for _, s, *_ in groups) / total)
    check(norm > 0. and temp > 0., 'Variance')
    design_matrix = np.concatenate([x.reshape(-1, x.shape[2]) for x, *_ in groups])
    design_matrix /= norm
    batches = [(s / temp, m, shuffled) for _, s, m, shuffled in groups]
    return design_matrix, batches, norm, temp, total


def objective(beta, x, batches, name, total):
    width = len(beta)
    correction = x @ beta
    grad = np.empty_like(correction)
    loss, start = 0., 0
    method = pairwise if name == 'pair' else conditional
    for base, mask, shuffled in batches:
        b, n = mask.shape
        part = slice(start, start + b * n)
        logits = correction[part].reshape(b, n, 1) + (base if name != 'flat' else np.zeros_like(base))
        labels = np.repeat(shuffled if name == 'shuffle' else mask, 2, axis=0)
        value, g = method(logits.transpose(0, 2, 1).reshape(-1, n), labels)
        loss += value.sum()
        grad[part] = g.reshape(b, 2, n).sum(1).ravel()
        start = part.stop
    check(start == len(x), 'Batch coverage')
    return loss / (2 * total) + .5 * beta @ beta / width, x.T @ grad / (2 * total) + beta / width


def learn(rows, y, mix, bank):
    x, batch, norm, temp, total = pack(features(rows, mix, bank))
    width = x.shape[1]
    info = {}
    params = np.zeros((width, 5))
    params[:, 1] = fit(rows['qi'], rows['qw'], bank, y)[:, 0]
    for name in COLUMNS:
        args = x, batch, name, total
        zero = np.zeros(width)
        start = objective(zero, *args)[0]
        result = minimize(objective, zero, args=args, method='L-BFGS-B', jac=True,
                          options=dict(maxiter=LIMIT, ftol=1.e-13, gtol=1.e-8))
        bound = .5 * width * result.jac @ result.jac
        check(np.isfinite(result.fun) and result.fun < start, 'Objective did not improve')
        params[:, ARMS.index(name)] = result.x * (temp / norm)
        info[name] = dict(steps=int(result.nit), start=float(start), final=float(result.fun),
                          bound=float(bound), certified=bool(bound <= (start - result.fun) * TOL))
    return params, dict(fits=info, usable=total, norm=float(norm), temp=float(temp))


def training(rows, mix, bank, params):
    moves, _ = encode(rows['qi'], rows['qw'], bank, params)
    _, _, steps = rank(rows, dict(zip(SLOTS, moves.values(), strict=True)))
    delta = hybrid(rows, steps, mix).mean(0).transpose(1, 0, 2)
    return {k: v.reshape(-1).tolist() for k, v in zip(ARMS, delta, strict=True)}


def evaluate(rows, probes, mix, bank, params):
    # Reuse the frozen movement, ranking and control positions without modifying prior runs.
    result, gate, tests, saved = assess(rows, probes, bank, params, mix)
    labels = dict(zip(OLD, ARMS, strict=True))
    labels['fair'] = 'fair'
    learned = {labels[k]: v for k, v in result.items()}
    outputs = {}
    for name, values in saved.items():
        prefix, _, key = name.partition('_')
        outputs[prefix + '_' + labels[key] if key else name] = values
    return learned, gate, tests, outputs
