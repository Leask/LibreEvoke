"""Subtract correction rates for fixed incumbent rank pairs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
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
from l1137_contrast import DRAWS, PARTS, basis
from l1139_reciprocal import ARMS
from l1141_ranknull import SEED, compare_banks, order

PARENTS = {
    'reciprocal-v1139': '3f20c84756e61cdbc558cd7171041362b9285ec9ce85b4a4fa86cb8067e8dd87',
    'contrast-v1137': '3445c2d621a80bc3a700b40cf5d287a78411dcadd1280db031601f74b7b06b13',
    'radial-v1140': 'b3993a1223cf99ac1930d1ec7ca0ee62e5c8d3654712ea6331dc2e25e6e7947a',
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
    files = ['l1-141-ranknull.md', 'l1141_ranknull.py', 'l1141_run.py', 'test_l1141.py']
    for name, h in PARENTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=PARENTS, count=N, seed=SEED, draws=DRAWS)


def run(small):
    prev = history('inject-v1135')
    lexicon = history('calibrated-v150')
    old = history('contrast-v1137')
    root = Path('../reciprocal-v1139')
    target = json.loads((root / 'results/fit.json').read_text())
    check(target['config']['arms'] == list(ARMS), 'Arm drift')
    anchor = {}
    for key in 'ab':
        path = root / 'data' / ('fit-' + key + '.npz')
        check(digest(path) == target['scores'][key]['sha'], 'Anchor scores')
        with np.load(path, allow_pickle=False) as z:
            anchor[key] = z['scores'][1, :, ARMS.index('soft')]
    db = prepare()
    q, d, _, keys = data(db)
    row, doc, term, role, _ = evidence(db)
    extra, k = prepare_extra()
    check(k == 2, 'Pair dose')
    out, records = {}, {}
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
        transform, _, _ = basis(delta, mass)
        banks, selections = {}, {}
        for arm, sample, pairs in treatments(db, keys, take, i, None, ref, w, extra, k):
            if arm == 'recycle':
                continue
            saved = prev[label]['models'][arm]
            fingerprint = sha256(pairs.astype('<i8').tobytes()).hexdigest()
            check(fingerprint == saved['selection'], 'Original sign roster')
            check(len(pairs) == N * k and len(np.unique(pairs)) == 2 * N * k, 'Dose')
            selections[arm] = fingerprint
            if arm.startswith('source_'):
                key = arm[-1]
                bank = order(anchor[key][i], pairs, sample @ transform)
                banks[key] = bank
                for name, value in zip(('rank', 'sign', 'x'), bank[:3], strict=True):
                    records[key + label + name] = value
        report = compare_banks(banks, old[label]['parts'])
        out[label] = dict(n=len(a), selections=selections, **report)
    passed = {p: all(h['parts'][p]['passed'] for h in out.values()) for p in PARTS}
    if not small:
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **records)
        return dict(history=out, passed=passed, data=digest(path))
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
