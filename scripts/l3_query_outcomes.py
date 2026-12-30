"""Grade-anchored join of both TRAIN readers before the locked screen."""

from math import fsum

import numpy as np

from l3_dense_readout import SYSTEMS
from l3_graded import D
from l3_rank_trace import ABSENT, CENSORED, CUT, fraction, summary, topics
from l3_query_precision import precise_screen
from l3_supply import require
from l3_train_heads import SPARSE, ledger
from l3_train_pairs import Panel


def trace_order(trace, eligible=None):
    """Each trace must be realizable as one weak order, not just plausible rows."""
    blocks = {}
    ranks = []
    for item in trace:
        counts = item.counts
        require(len(counts) == 4 and all(type(x) is int for x in counts), 'Rank count')
        ahead, tied, _, _ = counts
        ranks.append(ahead)
        if counts == ABSENT:
            continue
        require(min(ahead, tied) >= 0, 'Judged rank')
        prior, size = blocks.get(ahead, (counts, 0))
        require(counts == prior, 'Inconsistent tie block')
        blocks[ahead] = counts, size + 1

    known = unknown = 0
    for rank in sorted(blocks):
        counts, size = blocks[rank]
        require(rank == known and size == counts[1] + 1, 'Incomplete judged order')
        known += size
        if counts[2:] == CENSORED:
            # All later judged blocks are also below at least CUT unjudged rows.
            unknown = max(unknown, CUT)
        else:
            before, same = counts[2:]
            require(unknown <= before < CUT and same >= 0, 'Impossible unjudged order')
            unknown = before + same
    if eligible is not None:
        require(type(eligible) is int and known + unknown <= eligible, 'Trace population')
    return ranks


def _verify(row, pairs, ideal, useful):
    trace = row['trace']
    require(len(trace) == len(pairs) and row['no_gain'] == (not ideal)
            and row['no_useful'] == (not useful), 'Judgment denominator')
    require(type(row['eligible']) is int, 'Eligible population')
    trace_order(trace, row['eligible'])
    dcg = recall = judged = 0.
    for (pid, grade), item in zip(pairs, trace, strict=True):
        require((pid, grade) == item[:2], 'Source judgment')
        counts = item.counts
        if counts == ABSENT or counts[2:] == CENSORED:
            continue
        start = counts[0] + counts[2]
        width = 1 + counts[1] + counts[3]
        require(min(counts) >= 0 and start + width <= row['eligible'], 'Trace range')
        discount, hit = fraction(counts[:2], counts[2:])
        dcg += grade * discount
        recall += (grade >= 2) * hit
        judged += min(width, max(0, 10 - start)) / width
    require(abs(dcg / (ideal or 1) - row['ndcg10']) < 1.e-11
            and abs(recall / (useful or 1) - row['recall100']) < 1.e-11
            and abs(judged / 10 - row['judged10']) < 1.e-11, 'Trace readout')


def panel(group, sparse, signed, guard):
    """Reject a common labeling error even if all 47 readers agree."""
    ids = np.asarray(group.topics, dtype='<i4')
    for i, (topic, truth, (a, left), (b, right)) in enumerate(
            zip(group.topics, group.rows, sparse, signed, strict=True)):
        if i % 128 == 0:
            guard()
        require(topic == a == b and set(left) == set(SPARSE)
                and set(right) == set(SYSTEMS), 'Reader identity')
        require(right['dense']['lexical_visits'] == 0 and
                right['dense_bm25']['lexical_visits'] == left['bm25']['lexical_visits'],
                'Lexical visits')
        pairs = tuple(zip(*truth, strict=True))
        grades = truth[1]
        ideal = fsum(g * w for g, w in zip(sorted(grades, reverse=True), D))
        useful = sum(g >= 2 for g in grades)
        for row in (*left.values(), *right.values()):
            _verify(row, pairs, ideal, useful)
    ledgers = {}
    for run, names, dense in ((sparse, SPARSE, False), (signed, SYSTEMS, True)):
        for name in names:
            ledgers[name] = ledger([(i, row[name]) for i, row in run], ids, dense=dense)
    return Panel(ids, np.asarray(group.roots, dtype='<i4'), ledgers)


def analyze(study, pin, depth_runs, general_runs, guard):
    """Use the same topic and root rows for gates and descriptive attribution."""
    require(study.digest() == pin, 'Grading receipt')
    depth = panel(study.depth, *depth_runs, guard)
    general = panel(study.general, *general_runs, guard)
    guard()
    result = precise_screen(depth, general, np.asarray(study.fit_roots, dtype='<i4'))
    for role, frame, runs in (('depth', depth, depth_runs), ('general', general, general_runs)):
        guard()
        values, changes = topics(*runs, frame)
        entry = result[role]
        entry['trace'] = summary(values, frame.roots, slice(None), entry)
        entry['dense_entries_exits'] = changes.tolist()
        if role == 'general':
            roots, sizes = np.unique(frame.roots, return_counts=True)
            mask = frame.roots != roots[sizes.argmax()]
            subset = result['without_largest']
            subset['trace'] = summary(values, frame.roots, mask, subset)
    guard()
    return result
