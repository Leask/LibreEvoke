"""Intersect two source paths and their matched nulls at exact boundaries."""

from heapq import merge
from itertools import groupby

from l1_encode import check
from l1145_feasible import axes, limits, sweep


def tagged(key, events):
    for t, point, v in events:
        yield t, int(not point), key, v


def join(streams):
    events = merge(*(tagged(k, v) for k, v in streams.items()))
    state = {}
    for (t, side), block in groupby(events, key=lambda e: e[:2]):
        changed = set()
        for _, _, k, v in block:
            check(k not in changed, 'Duplicate update')
            state[k] = v
            changed.add(k)
        check(state.keys() == streams.keys(), 'Missing initial state')
        yield t, not side, changed, state.copy()


def beats(v, baseline, subset):
    return all(v[j] > baseline[j] for j in subset)


def diagnose(rows, groups, links, fold, dual, scores, ratios, noise, previous):
    labels, scales, cols, targets = axes(groups, links, fold, dual, scores, rows)
    lower = limits(labels, scales, targets, True)
    selected = {scope: [i for i, label in enumerate(labels) if label.startswith(scope + '/dual')]
                for scope in ('all', 'outside')}
    streams = {}
    for k, ratio in ratios.items():
        for name, title in [(k, scores['teacher']), ('null_' + k, noise)]:
            streams[name] = sweep(rows, scores['soft'], title, ratio, cols, targets['soft'])

    # Each count records [isolated boundary evaluations, open intervals].
    modes = ('strong', 'add_full', 'add_outside', 'matched')
    counts = {mode: {k: [0, 0] for k in ('a', 'b', 'both')} for mode in modes}
    native = {k: [0, 0] for k in 'ab'}
    regions = [0, 0]
    last = None
    for t, point, changed, state in join(streams):
        if t < 1 or (t == 1 and point):
            last = state
        j = int(not point)
        regions[j] += 1
        first = {}
        for k in 'ab':
            v = state[k]
            null = state['null_' + k]
            live = all(x >= y for x, y in zip(v, lower, strict=True))
            if live and k in changed:
                native[k][j] += 1
            full = live and beats(v, null, selected['all'])
            outer = live and beats(v, null, selected['outside'])
            for mode, ok in zip(modes, (live, full, outer, full and outer), strict=True):
                counts[mode][k][j] += int(ok)
                if k == 'a':
                    first[mode] = ok
                elif ok and first[mode]:
                    counts[mode]['both'][j] += 1

    check(regions[0] == regions[1], 'Incomplete refinement')
    for k in streams:
        check(last[k] == tuple(targets[k]), 'Drift at nominal multiplier')
    for k in 'ab':
        old = previous[k]['strong']
        check(native[k][0] == old['points'] and sum(native[k]) == old['feasible'],
              'Native region drift')
    return dict(regions=regions, counts=counts, native=native,
                feasible=bool(sum(counts['matched']['both'])))
