"""Separate strict reversal frequency from correct orientation in old FIT."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l115_run import inputs
from l122_contrast import intervene
from l123_run import margins, prepare, universe
from l127_run import witness
from l133_run import scores
from l134_head import feature_bank
from l134_run import features

PARENT = '2f9d70af7d3888a45dcb288c7170eb009309edac00a281b62056084779f282fc'


def config():
    files = ['l1-35-polarity.md', 'l135_run.py', 'test_l135.py']
    check(digest(Path('../discrimination-v134/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def polarity(x):
    check(np.isfinite(x).all() and x.shape[1] == 2, 'Margins')
    w = (x > 0.).all(1)
    loss = (x < 0.).all(1)
    signed = w.astype(int) - loss.astype(int)
    return np.column_stack((w, abs(signed), signed))


def breakdown(y, ref, group, link):
    ids, inv = np.unique(group, return_inverse=True)
    _, labels = np.unique(link[ids], return_inverse=True)

    def macro(x):
        return np.bincount(inv, x) / np.bincount(inv)

    both = (y[:, 1] * ref[:, 1]) > 0
    out = dict(counts=y.sum(0).tolist(), common=int(both.sum()),
               net_common=int((y[both, 0] - ref[both, 0]).sum()))
    for i, k in enumerate(('win', 'reverse', 'polar')):
        v = macro(y[:, i] - ref[:, i])
        lv = np.bincount(labels, v) / np.bincount(labels)
        out[k] = dict(mean=float(macro(y[:, i]).mean()), component=interval(v), linked=interval(lv))
    check(np.all(2 * y[:, 0] == y[:, 1] + y[:, 2]), 'Identity')
    return out


def certificate(x, y, frozen, group, link):
    use = (x != 0) & (y != 0)
    masks = dict(agree=use & (x == y), conflict=use & (x != y),
                 qwen=(x != 0) & (y == 0), dense=(y != 0) & (x == 0),
                 neither=(x == 0) & (y == 0))
    check((np.sum(list(masks.values()), axis=0) == 1).all(), 'Partition')
    out = {}
    for k, mask in masks.items():
        missing = mask & (frozen == 0)
        out[k] = dict(n=int(mask.sum()), groups=len(np.unique(group[mask])),
                      linked=len(np.unique(link[group[mask]])),
                      qwen=int((x[mask] > 0).sum()), dense=int((y[mask] > 0).sum()),
                      uncovered=int(missing.sum()), right=int((x[missing] > 0).sum()),
                      right_dense=int((y[missing] > 0).sum()))
    return out


def run(small):
    db = prepare()
    x, qi, q, slots, docs = features(db)
    with chdir('../exchange-v115'):
        src, f, raw, _, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]

    def matrix(a, b):
        s = src[0][0][a].astype(float) @ docs[b].astype(float).T
        t = src[2][0][a].astype(float) @ lex[b].astype(float).T
        return s.toarray() + float(f['alpha']) * t.toarray()

    sparse, _ = scores(db, pairs, small, False, matrix)
    dense, _ = scores(db, pairs, small, True, None)
    models = dict(frozen=sparse['frozen'], local=sparse['learned'], dense=dense['frozen'],
                  centered=dense['learned'], qwen=witness(db, pairs))
    with chdir('../discrimination-v134'):
        coefficients = receipt('fit')['scores']['weights']
    for k in ['learned', 'flipped']:
        models[k] = np.full(len(pairs), np.nan)
    for block in np.unique(db['block'][ix[:, 0]]):
        held = db['block'] == block
        train = np.zeros(len(q), bool)
        train[qi[~held]] = True
        z = feature_bank(q, slots, train, docs[np.unique(db['ids'][~held])])
        for k in ['learned', 'flipped']:
            moved = intervene(q, z @ np.asarray(coefficients[str(block)][k]))
            models[k][held] = (x[held] * moved[qi[held]]).sum(1) + db['bm'][held]
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in models.items()}
    y = {k: polarity(v) for k, v in m.items()}
    arms = {}
    for k, values in y.items():
        ref = y['dense'] if k == 'centered' else y['frozen']
        arms[k] = breakdown(values, ref, g, db['links'])
        print(k, arms[k]['counts'])
    if not small:
        expected = dict(frozen=3040, dense=3066, qwen=3342, centered=3312,
                        local=3032, learned=3057, flipped=3097)
        check({k: a['counts'][0] for k, a in arms.items()} == expected, 'Replay drift')
    strict = certificate(y['qwen'][:, 2], y['dense'][:, 2], y['frozen'][:, 2], g, db['links'])
    contrast = certificate(np.sign(m['qwen'].sum(1)), np.sign(m['dense'].sum(1)),
                           y['frozen'][:, 2], g, db['links'])
    return dict(arms=arms, strict=strict, contrast=contrast)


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
