"""Does a teacher contribute preference information beyond another channel?"""

import numpy as np

from l1_encode import check
from l2_teacher_panel import SEED

ARMS = ('Hybrid', 'Dense', 'Cross', 'WrongD', 'WrongC', 'HD', 'HD0', 'HDC', 'HDC0')
CONTRASTS = {'HD': ('Hybrid', 'HD0'), 'HDC': ('HD', 'HDC0', 'Hybrid')}


def channels(raw):
    check(raw.ndim == 2 and raw.shape[1] == 5 and np.isfinite(raw).all(), 'Channels')
    centered = raw - raw.mean(0)
    spread = raw.std(0)
    z = np.divide(centered, spread, out=np.zeros_like(centered), where=np.ptp(raw, axis=0) > 0.)
    h, d, c, wrong_d, wrong_c = z.T
    values = np.column_stack([z, h + d, h + wrong_d, h + d + c, h + d + wrong_c])
    # Use transitive tie classes for both DCG and preferences after cancellation.
    return np.rint(values * 1.e12).astype('i8')


def ndcg(table, gold):
    """Expected DCG on fully judged lists, including negative teacher logits."""
    discount = np.r_[0., np.cumsum(1. / np.log2(2. + np.arange(10)))]
    gain = np.zeros(table.shape[1])
    for index in gold:
        above = np.count_nonzero(table > table[index], axis=0)
        tied = np.count_nonzero(table == table[index], axis=0)
        gain += (discount[np.minimum(above + tied, 10)] - discount[np.minimum(above, 10)]) / tied
    return gain / discount[min(len(gold), 10)]


def evaluate(raw, rows):
    n = len(rows['groups'])
    check(len(rows['owner']) == len(raw), 'Panel units')
    value = np.zeros((n, len(ARMS), 3))
    value[:, :, 2] = np.nan
    totals = dict(pairs=0, outside=0, both_fail=0, recovered=0, both_correct=0, damaged=0)
    crossed, all_pairs = [], []
    for i in range(n):
        ix = rows['owner'] == i
        table = channels(raw[ix])
        y = rows['grade'][ix]
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        check(len(pos) and len(neg) and len(pos) + len(neg) == len(y), 'Human pair')
        a, b = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
        outside = rows['outside'][ix][b]
        margin = table[a] - table[b]
        credit = .5 * (1. + np.sign(margin))
        both = (margin[:, 0] <= 0.) & (margin[:, 1] <= 0.)
        correct = (margin[:, 0] > 0.) & (margin[:, 1] > 0.)
        totals['pairs'] += len(credit)
        totals['outside'] += int(outside.sum())
        totals['both_fail'] += int(both.sum())
        totals['both_correct'] += int(correct.sum())
        totals['recovered'] += int((both & (margin[:, ARMS.index('HDC')] > 0.)).sum())
        totals['damaged'] += int((correct & (margin[:, ARMS.index('HDC')] <= 0.)).sum())
        value[i, :, 0] = credit.mean(0)
        value[i, :, 1] = ndcg(table, pos)
        if outside.any():
            value[i, :, 2] = credit[outside].mean(0)
        # Uniform per question, uniform within a question, not a flat pair total.
        for left, refs in CONTRASTS.items():
            for right in refs:
                diff = credit[:, ARMS.index(left)] - credit[:, ARMS.index(right)]
                crossed.append((np.maximum(diff, 0.).mean(), np.maximum(-diff, 0.).mean()))
        all_pairs.append(len(credit))
    check(sum(all_pairs) == totals['pairs'], 'Pair coverage')
    return value, totals, np.asarray(crossed).reshape(n, -1, 2)


def paired(delta, group, draws):
    good = np.isfinite(delta)
    check(good.any(), 'No observations')
    totals = np.bincount(group[good], weights=delta[good], minlength=draws.shape[1])
    sizes = np.bincount(group[good], minlength=draws.shape[1])
    denom = sizes[draws].sum(axis=1)
    check((denom > 0).all(), 'Empty resample')
    sample = totals[draws].sum(axis=1) / denom
    return dict(mean=float(delta[good].mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                better=int((delta > 1.e-12).sum()), worse=int((delta < -1.e-12).sum()))


def gates(contrasts, recovered):
    def passes(name, guards):
        ref = contrasts[name]
        gain = all(v['accuracy']['mean'] >= .01 and v['accuracy']['ci'][0] > 0. for v in ref.values())
        holds = all(ref[k][metric]['mean'] >= -1.e-12 for k in guards for metric in ('ndcg', 'outside'))
        return bool(gain and holds)

    return dict(dense=passes('HD', ('Hybrid',)), cross=passes('HDC', ('HD', 'Hybrid')) and recovered > 0)


def judge(raw, rows):
    values, counts, gross = evaluate(raw, rows)
    fields = ('accuracy', 'ndcg', 'outside')
    _, group = np.unique(rows['groups'], return_inverse=True)
    n = int(group.max() + 1)
    draws = np.random.default_rng(SEED).integers(n, size=(4096, n))
    contrasts, j = {}, 0
    for left, refs in CONTRASTS.items():
        result = {}
        for right in refs:
            diff = values[:, ARMS.index(left)] - values[:, ARMS.index(right)]
            result[right] = {k: paired(v, group, draws) for k, v in zip(fields, diff.T, strict=True)}
            gain, damage = gross[:, j, :].mean(0)
            result[right].update(gain=float(gain), damage=float(damage))
            check(abs(gain - damage - diff[:, 0].mean()) <= 1.e-12, 'Gross accounting')
            j += 1
        contrasts[left] = result
    summary = gates(contrasts, counts['recovered'])
    means = {k: dict(zip(fields, v.tolist(), strict=True))
             for k, v in zip(ARMS, np.nanmean(values, axis=0), strict=True)}
    counts['outside_questions'] = int(np.isfinite(values[:, 0, 2]).sum())
    return dict(summary=summary, contrasts=contrasts, counts=counts, arms=means), values, gross
