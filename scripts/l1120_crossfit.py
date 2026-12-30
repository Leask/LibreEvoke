"""Nested training on the pre-existing linked folds."""

from itertools import combinations

import numpy as np

from l1_encode import check
from l1118_switches import choose, panels, score, search

ARMS = ('lexical', 'document', 'grid', 'slack', 'previous',
        'guard', 'free', 'forward', 'backward')


def schedule(blocks, targets):
    ids = sorted(set(int(i) for i in blocks))
    check(ids == list(range(5)) and set(targets) <= set(ids), 'Five folds required')
    return [(i, j) for i, j in combinations(ids, 2) if i in targets or j in targets]


def check_split(db, keys, excluded):
    hold = np.isin(db['block'], excluded)
    links = db['links'][db['group']]
    for v in (links, keys[:, 0], keys[:, 1]):
        check(not np.intersect1d(v[hold], v[~hold]).size, 'Inner crossing')
    check(set(np.unique(db['block'][~hold])) == set(range(5)) - set(excluded), 'Split')
    return hold


def stitch(block, outer, models, step):
    """Both circular controls exclude outer, but include each source."""
    check(step in (-1, 0, 1), 'Step')
    ids = sorted(set(block) - {outer})
    z = np.full((len(block), 11), np.nan)
    for j, source in enumerate(ids):
        omitted = ids[(j + step) % len(ids)]
        check((source == omitted) == (step == 0), 'Rotation')
        pair = tuple(sorted((int(outer), int(omitted))))
        pick = block == source
        z[pick] = models[pair][pick]
    held = block == outer
    check(np.isnan(z[held]).all() and np.isfinite(z[~held]).all(), 'Missing or exposed rows')
    return z


def decide(db, paired, outer, models):
    held = db['block'] == outer
    inputs = panels(db, paired, held)
    choices = {}
    for step, name in [(0, 'guard'), (1, 'forward'), (-1, 'backward')]:
        z = stitch(db['block'], outer, models, step)
        reference = score((z[:, 0] + db['sem'])[:, None], inputs)[0]
        values = search(z[:, 1], z[:, 2:], z[:, 0], inputs)
        for key in ([name] if step else ['guard', 'free']):
            rule = 'free' if key == 'free' else 'guard'
            choices[key] = choose(values, reference, rule)
            choices[key]['anchor'] = reference.tolist()
    return choices


def screen(tables, other):
    out = other['dual']['arms']
    rank = tables['dual']['arms']
    return dict(better={k: bool((np.array(rank['guard']) > np.array(rank[k]) + 1.e-12).all())
                        for k in ARMS if k != 'guard'},
                outside=all(out['guard'][j][0] > out['lexical'][j][0] for j in (0, 1)),
                retain={k: bool((np.array(tables[k]['arms']['guard'][0]) + 1.e-12
                                 >= tables[k]['arms']['lexical'][0]).all())
                        for k in ('agree', 'ordinary')})
