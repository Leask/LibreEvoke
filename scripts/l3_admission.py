"""Cross-cutoff readout on verified j3002 inputs, not a new ranking."""

import numpy as np

from l3_attribution import clustered, interval, shares
from l3_frontier import Topic
from l3_judgment_gap import DISCOUNT, PAIRS, weights
from l3_target_credit import same


BINS = ('admitted', 'boundary', 'below', 'absent')
FIELDS = ('opportunity', 'damage', 'net')


def partition(delta, membership, score):
    """Each positive contributes once. A partial tie need not mean zero gain."""
    if (delta.ndim != 1 or not delta.size or membership.shape != delta.shape
            or score.shape != delta.shape or not np.isfinite([delta, membership, score]).all()
            or (score < 0).any() or (membership < 0).any() or (membership > 1).any()
            or ((score == 0) & (membership != 0)).any()
            or ((membership == 0) & (delta < 0)).any()):
        raise ValueError('Inconsistent positive credit')
    bucket = np.select([score == 0, membership == 0, membership < 1], [3, 2, 1], default=0)
    values = (delta.clip(min=0), delta.clip(max=0), delta)
    table = np.stack([np.bincount(bucket, weights=x, minlength=4) for x in values])
    same(table.sum(axis=1), [x.sum() for x in values])
    same(table[0] + table[1], table[2])
    return table


def read(teacher, student, pos, changes, expected):
    """Check both reference rows and the ordered per-positive ledger."""
    if (teacher.shape != student.shape or not pos.size or pos.ndim != 1
            or pos.dtype.kind not in 'iu' or pos.min() < 0 or pos.max() >= teacher.size
            or len(np.unique(pos)) != len(pos) or changes.shape != (2, len(pos))
            or expected.shape != (2, 2)):
        raise ValueError('Misaligned positive or metric')
    left = weights(teacher, sparse=False)[:, pos]
    right = weights(student, sparse=True)[:, pos]
    denom = np.array([DISCOUNT[min(len(pos), 10)], len(pos)])
    same(np.stack([left.sum(1), right.sum(1)]) / denom, expected)
    same((left - right) / denom[:, None], changes)
    return partition(changes[0], right[1], student[pos])


def contrast(row):
    margin = row[0] - row[2] - row[3]
    return np.array([margin - row[1], margin, margin + row[1]])


def summarize(rows, groups, draws, stats):
    """All denominators and bootstrap units must agree with the parent."""
    x = np.stack(rows)
    totals = x.sum(axis=2)
    dist = clustered(totals, groups, draws)
    for j, field in enumerate(FIELDS):
        cell = stats[field]
        same([totals[:, j].mean(), *interval(dist[:, j])], [cell['mean'], *cell['ci']])
    gross = x[:, 0]
    out = shares(gross, groups, draws, BINS)
    for j, name in enumerate(BINS):
        cell = out['categories'][name]
        cell.update(damage_mean=float(x[:, 1, j].mean()), net_mean=float(x[:, 2, j].mean()))
    sample = clustered(gross, groups, draws)
    mass = sample.sum(axis=1)
    valid = mass > 0.
    if int(valid.sum()) != out['draws']:
        raise ValueError('Mismatched denominators')
    margins = contrast((sample[valid] / mass[valid, None]).T)
    out['admission_minus_outside'] = dict(
        lower_center_upper=contrast(gross.sum(0) / gross.sum()).tolist() if gross.sum() else None,
        center_ci=interval(margins[1]),
        ambiguity_span=([interval(margins[0])[0], interval(margins[2])[1]] if valid.any() else None))
    return out


def replay(prepared, records, stats):
    """Caller already verified the parents, solved ledger, and target credits."""
    q, token, post, truth, cosines, slots, _, _, tables, visits, scale, groups, draws = prepared
    if (q.shape != token.shape or q.shape != (len(groups), post.shape[0])
            or cosines.ndim != 2 or len(cosines) != len(groups) or not slots.size
            or slots.shape != (post.shape[1],) or slots.dtype.kind not in 'iu'
            or slots.min() < 0 or slots.max() >= cosines.shape[1]
            or not np.isfinite(scale) or scale <= 0.):
        raise ValueError('Parent layout')
    np.testing.assert_array_equal(q.indptr, token.indptr)
    np.testing.assert_array_equal(q.indices, token.indices)
    rows = {pair: [] for pair in PAIRS}
    for i, (record, gold, group) in enumerate(zip(records, truth, groups, strict=True)):
        ids, grades, chosen = gold
        pos = ids[grades == 3]
        a, b = q.indptr[i:i + 2]
        if (record['topic'] != i or record['group'] != group or b - a < 64
                or record['positives'] != pos.tolist() or np.any(chosen)
                or set(grades) != {1, 3} or record['visits'] != visits[i]):
            raise ValueError('Ledger lineage')
        np.testing.assert_array_equal(q.data[a + 64:b], token.data[a + 64:b])
        topic = Topic(post[q.indices[a:b]], q.data[a:b], token.data[a:a + 64], ids, grades)
        support = (topic.semantic[pos] > 0.).astype(int) + 2 * (topic.lex[pos] > 0.)
        if topic.postings.nnz != visits[i] or record['support'] != support.tolist():
            raise ValueError('Posting support')
        dense = cosines[i, slots]
        systems = dict(WeMM=dense, WeMM_BM25=dense + scale * topic.lex,
                       Token=topic.old, Hybrid=topic.scores(topic.base))
        for pair in PAIRS:
            teacher, student = pair
            changes = np.array([record[k][student]['change'] for k in ('10', '100')])
            expected = np.stack([tables[key][i, :2] for key in pair])
            rows[pair].append(read(systems[teacher], systems[student], pos, changes, expected))
    return {f'{a}_minus_{b}': summarize(grouped, groups, draws, stats[b + '10'])
            for (a, b), grouped in rows.items()}
