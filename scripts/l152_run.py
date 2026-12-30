"""Compare within-document votes on the same lexical mass."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l147_run import evaluate
from l151_run import PARENT as SOURCE, evidence
from l152_votes import credit, subsets

PARENT = '51f0b5c1ab0c9a5689de6d381d082643bc483b774bff755d4ae57d0e8667704f'


def config():
    files = ['l1-52-votes.md', 'l152_votes.py', 'l152_run.py', 'test_l152.py']
    check(digest(Path('../within-v151/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../calibrated-v150/results/fit.json')) == SOURCE, 'Training fit')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, source=SOURCE)


def run(small):
    with chdir('../calibrated-v150'):
        history = receipt('fit')['scores']['history']
    with chdir('../within-v151'):
        parent = receipt('fit')['scores']
    db = prepare()
    row, pos, query, d, roleset, _ = evidence(db)
    fold = db['block']
    by_doc = np.full(d.shape[0], -1)
    by_doc[db['ids']] = fold
    check((by_doc[db['ids']] == fold).all(), 'Split product')
    products = np.repeat(np.arange(len(by_doc)), np.diff(d.indptr))
    weight = d.data.astype(float)
    scores = dict(frozen=db['sem'] + db['bm'])
    for block in ([1] if small else np.unique(fold)):
        w = history[str(block)]
        coef = np.array(w['learned']['weights'])
        col = np.flatnonzero(by_doc[products] == block)
        check((roleset[col] >= 0).all(), 'Missing role')
        mult = subsets(products[col], weight[col], roleset[col], coef)
        keep = fold == block
        hits = keep[row]
        local = np.searchsorted(col, pos[hits])
        check(np.array_equal(col[local], pos[hits]), 'Wrong match')
        for k, v in mult:
            if k not in scores:
                scores[k] = np.full(len(fold), np.nan)
            projected = (weight[col] * v).astype('f')
            check((projected > 0.).all() and np.isfinite(projected).all(), 'Support')
            y = np.bincount(row[hits], query[hits] * projected[local], minlength=len(fold))
            scores[k][keep] = db['sem'][keep] + y[keep]
    result = evaluate(db, scores, small)
    parts = {}
    for key in ('dual', 'ordinary'):
        arms = result[key]['arms']
        for k in ('frozen', 'prior', 'learned'):
            if not small:
                check(arms[k]['wins'] == parent[key]['arms'][k]['wins'], 'Replay drift')
        parts[key] = credit({k: v['wins'] for k, v in arms.items()})
        parts[key + '_macro'] = credit({k: v['mean'] for k, v in arms.items()})
    parts['signed'] = credit({k: v['counts'][2] for k, v in result['detail'].items()})
    return dict(result, credit=parts)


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
