"""Measure per-question reach, not learned policy quality."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l149_role import design as lexical
from l149_run import evidence
from l154_run import data
from l156_response import hits
from l156_run import PARENT as TEACHER, sources
from l160_common import design, roles
from l165_reach import compare

PARENT = 'bae4aaca983eb7bb55e5118b016eefcb3f14cdce4bfa47259e9ea45ab809279b'


def config():
    files = ['l1-65-reach.md', 'l165_reach.py', 'l165_run.py', 'test_l165.py']
    check(digest(Path('../dyad-v164/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, teacher=TEACHER)


def run(small):
    db = prepare()
    q, d, loc, keys = data(db)
    n = len(keys)
    hit = hits(q, d, keys)
    source = sources(db)
    with Path('../calibrated-v150/results/fit.json').open() as f:
        history = json.load(f)['scores']['history']
    row, doc, term, role, _ = evidence(db)
    lx = lexical(n, row, doc * term, role)
    check(np.allclose(lx.sum(1), db['bm'], rtol=0., atol=1.e-12), 'Lexical')
    out = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        lex, teacher = source(block)
        base = db['sem'] + lex
        code = roles(d, loc, keys[~held, 1])
        sx, _ = design(hit, d, keys, code)
        check(np.allclose(sx.sum(1), db['sem'], rtol=0., atol=1.e-12), 'Semantic')
        weighted = lx * np.array(history[str(block)]['learned']['weights'])
        check(np.allclose(weighted.sum(1), lex, rtol=1.e-6, atol=1.e-8), 'Role replay')
        both = np.column_stack([lx, sx])
        boxes = dict(lex=(db['sem'], lx, .25, 4.),
                     relative=(db['sem'], weighted, .5, 1.5),
                     semantic=(lex, sx, .5, 1.5),
                     both=(np.zeros(n), both, np.repeat([.25, .5], [10, 36]),
                           np.repeat([4., 1.5], [10, 36])))
        result = out[str(block)] = {}
        for key in ('dual', 'ordinary'):
            ix = db[key]
            ix = ix[held[ix[:, 0]]]
            batches = [compare(boxes, base, teacher, ix[i:i + 8192]) for i in range(0, len(ix), 8192)]
            result[key] = merge(batches)
        print(block, result['dual']['counts'])
    combined = {k: merge([v[k] for v in out.values()]) for k in ('dual', 'ordinary')}
    if not small:
        for k, counts in dict(dual=(3047, 3269), ordinary=(322995, 349651)).items():
            check(tuple(combined[k]['counts'][t] for t in ('old', 'new')) == counts, 'Replay')
    return dict(combined, blocks=out)


def merge(rows):
    if isinstance(rows[0], dict):
        return {k: merge([v[k] for v in rows]) for k in rows[0]}
    return np.sum(rows, axis=0).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
