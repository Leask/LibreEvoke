"""Additional evidence for a training-only cross-encoder, no index changes."""

from html import unescape
import re

import numpy as np

from l2_groups import coverage
from l2_metrics import delta, evaluate

FIELDS = ('product_brand', 'product_color', 'product_bullet_point', 'product_description')
CONTROL = ('Title', 'Swap', 'Blank', 'Hybrid')


def extra(title, fields):
    parts = []
    for value, limit in zip(fields, (32, 32, 128, 128), strict=True):
        plain = re.sub(r'<[^>]*>', ' ', unescape(value or ''))
        block = ' '.join(plain.split())[:limit].strip()
        if block and block not in title and block not in parts:
            parts.append(block)
    return '\n'.join(parts)


def rotate(blocks, sizes):
    if len(blocks) != sum(sizes) or not (sizes > 0).all():
        raise ValueError('Invalid peer groups')
    other = list(blocks)
    for b, n in zip(sizes.cumsum(), sizes, strict=True):
        ids = [i for i in range(b - n, b) if blocks[i]]
        ids.sort(key=lambda i: (len(blocks[i]), i))
        for i, j in zip(ids, ids[1:] + ids[:1], strict=True):
            other[i] = blocks[j]
    return other


def augment(teacher, queries, titles, words, swapped, text, blank):
    n = len(queries)
    if not all(len(x) == n for x in (titles, words, swapped, text, blank)):
        raise ValueError('Input alignment')
    values = dict(Own=text.copy(), Swap=text.copy(), Blank=blank.copy())
    indices, slots, prompts, items = {}, [], [], []

    def request(k, i, q, block):
        if not block:
            return
        key = (q, titles[i] + '\n' + block)
        if key not in indices:
            indices[key] = len(items)
            prompts.append(q)
            items.append(key[1])
        slots.append((k, i, indices[key]))

    for i, q in enumerate(queries):
        if not q or bool(words[i]) != bool(swapped[i]):
            raise ValueError('Changed availability')
        request('Own', i, q, words[i])
        request('Swap', i, q, swapped[i])
        request('Blank', i, '', words[i])
    if slots:
        out = teacher(prompts, items)
        if len(out) != len(items) or not np.isfinite(out).all():
            raise ValueError('Incomplete teacher')
        for k, i, j in slots:
            values[k][i] = out[j]
    return values, dict(calls=len(items), reused=len(slots) - len(items),
                        extras=sum(bool(x) for x in words),
                        different=sum(x != y for x, y in zip(words, swapped, strict=True)))


def decompose(own, ref, grade, sizes):
    changes = []
    for b, n in zip(sizes.cumsum(), sizes, strict=True):
        s = slice(b - n, b)
        g = grade[s]
        i, j = np.nonzero(g[:, None] > g)
        if not len(i):
            raise ValueError('Expected strict edge')
        x, y = [np.sign(z[s][i] - z[s][j]) for z in (own, ref)]
        # Average half-credit counts in the same precision as strict accuracy.
        change = .5 * np.subtract(x, y, dtype=np.float64)
        changes.append([np.maximum(change, 0.).mean(), np.maximum(-change, 0.).mean(),
                        (x != y).mean()])
    return dict(zip(('improved', 'damaged', 'discordant'), np.mean(changes, axis=0).tolist(), strict=True))


def decide(scores, grade, sizes):
    if set(scores) != {'Own', *CONTROL}:
        raise ValueError('Incomplete controls')
    stats, obs = {}, {}
    for name, z in scores.items():
        ndcg, strict = evaluate(z, grade, sizes).T
        obs[name] = dict(ndcg=ndcg, strict=strict, events=coverage(z, grade, sizes))
        if not np.isfinite(strict).all() or np.std(z) == 0:
            raise ValueError('Degenerate observations')
        stats[name] = {k: float(v.mean()) for k, v in obs[name].items()}
    effects = {name: {k: delta(x, obs[name][k]) for k, x in obs['Own'].items()} for name in CONTROL}
    pairs = {}
    for name in ('Hybrid', 'Title'):
        p = decompose(scores['Own'], scores[name], grade, sizes)
        if abs(p['improved'] - p['damaged'] - effects[name]['strict']['mean']) > 1.e-10:
            raise ValueError('Paired contributions')
        pairs[name] = p
    checks = dict(margin=min(effects[k]['ndcg']['mean'] for k in ('Title', 'Swap')) >= .002,
                  lower=min(effects[k]['ndcg']['ci'][0] for k in CONTROL) > 0.,
                  strict=effects['Title']['strict']['mean'] >= 0. and effects['Hybrid']['strict']['mean'] > 0.)
    return dict(stats=stats, effects=effects, pairs=pairs, checks=checks, advance=all(checks.values()))
