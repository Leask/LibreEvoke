"""Counterfactual frozen code swaps. No fitting and no raw text output."""

import numpy as np

from l2_metrics import delta

CONFIGS = ('zero', 'q', 'd', 'both')
LABELS = ('known', 'ndcg', 'strict')


def changed(a, b):
    if a.shape != b.shape or not a.has_canonical_format or not b.has_canonical_format:
        raise ValueError('Unaligned matrices')
    diff = a != b
    flip = a.sign() != b.sign()
    return dict(values=int(diff.nnz), support=int(flip.nnz),
                rows=int(np.count_nonzero(np.diff(diff.indptr))),
                support_rows=int(np.count_nonzero(np.diff(flip.indptr))))


def effects(zero, q, d, both):
    stack = np.stack((zero, q, d, both))
    if (stack.ndim != 2 or not np.all(np.isnan(stack) == np.isnan(zero))
            or np.isinf(stack).any()):
        raise ValueError('Metric support changed')
    zero, q, d, both = stack[:, np.isfinite(zero)]
    interaction = both - q - d + zero
    moves = dict(q=q - zero, d=d - zero, both=both - zero,
                 query_share=q - zero + .5 * interaction,
                 document_share=d - zero + .5 * interaction, interaction=interaction)
    result = {}
    for k, x in moves.items():
        result[k] = dict(**delta(x, np.zeros_like(x)), absolute=float(np.abs(x).mean()),
                         changed=int(np.count_nonzero(x)), count=len(x))
    return result


def summarize(observations):
    if set(observations) != {'A', 'B'}:
        raise ValueError('Missing direction')
    stats = {}
    for i, metric in enumerate(LABELS):
        stats[metric] = effects(*[np.concatenate([observations[f][k][i] for f in 'AB']) for k in CONFIGS])
    need = any(stats['ndcg'][k]['absolute'] > .001 or
               stats['known'][k]['changed'] > .01 * stats['known'][k]['count'] for k in ('q', 'd'))
    return dict(effects=stats, second_layout=need)
