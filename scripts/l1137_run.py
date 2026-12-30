"""Measure signed training agreement without fitting or evaluating a ranker."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_bias import balance
from l123_run import prepare
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits, stats
from l1120_crossfit import check_split
from l1124_softcells import design
from l1135_inject import N, prepare_extra, treatments
from l1136_run import CENSUS, FROZEN, PARENT
from l1137_contrast import DRAWS, PARTS, SEED, analyze, group

PARENTS = {
    'even-v1136': '92553d415c6d3305339e2fe17d174c8a87621695c355078af85b4a0f83b93b65',
    'inject-v1135': PARENT,
    'calibrated-v150': LEX,
    'anchorbank-v1132': FROZEN,
    'supervision-v1134': CENSUS,
}


def history(name):
    path = Path('..') / name / 'results' / 'fit.json'
    check(digest(path) == PARENTS[name], 'Input drift')
    return json.loads(path.read_text())['scores']['history']


def config():
    files = ['l1-137-contrast.md', 'l1137_contrast.py', 'l1137_run.py', 'test_l1137.py']
    for name, h in PARENTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=PARENTS, count=N, seed=SEED, draws=DRAWS)


def run(small):
    prev = history('inject-v1135')
    lexicon = history('calibrated-v150')
    db = prepare()
    q, d, _, keys = data(db)
    row, doc, term, role, _ = evidence(db)
    extra, k = prepare_extra()
    check(k == 2, 'Pair dose')
    out = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        w = np.asarray(lexicon[label]['learned']['weights'])
        ref = stats(d, keys[~take, 1])
        keep = np.flatnonzero(~take)
        remap = np.full(len(keys), -1, dtype=int)
        remap[keep] = np.arange(len(keep))
        use = ~take[row]
        lex = predict(len(keep), remap[row[use]], doc[use], term[use], role[use], w)
        grid = design(hits(q, d, keys[keep]), len(keep), ref, 'both')
        check(np.max(abs(grid.sum(1) - db['sem'][keep])) < 1.e-11, 'Semantic replay')
        train = np.column_stack([lex, grid])
        ix = db['ordinary']
        a, b = ix[~take[ix[:, 0]]].T
        check(not take[b].any(), 'Mixed training pair')
        mass = balance(db['group'][a])
        delta = train[remap[a]] - train[remap[b]]
        banks, selections = {}, {}
        for arm, sample, pairs in treatments(db, keys, take, i, None, ref, w, extra, k):
            if arm == 'recycle':
                continue
            saved = prev[label]['models'][arm]
            fingerprint = sha256(pairs.astype('<i8').tobytes()).hexdigest()
            check(fingerprint == saved['selection'], 'Original sign roster')
            check(len(pairs) == N * k and len(np.unique(pairs)) == 2 * N * k, 'Dose')
            selections[arm] = fingerprint
            banks[arm] = group(sample, pairs, k)
        out[label] = dict(n=len(a), selections=selections, **analyze(delta, mass, banks))
    passed = {p: all(h['parts'][p]['passed'] for h in out.values()) for p in PARTS}
    return dict(history=out, passed=passed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    if mode == 'fit':
        check(scores['history']['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, scores['passed'])


if __name__ == '__main__':
    main()
