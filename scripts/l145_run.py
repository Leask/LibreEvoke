"""Privileged extraction witness using the exact historical activation mask."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import OUT, receipt
from l110_fresh import fingerprint
from l123_run import compare, margins, prepare
from l126_witness import texts
from l127_router import match
from l133_run import dense_tables
from l135_run import breakdown, polarity
from l136_imprint import budget, dense_row, move
from l141_run import SEED, privileged
from l144_synthesis import encode
from l145_extract import MODES, plan

PARENT = '0f7773050d02f02e9a3a0e678a4836ac6dc7d72a6f2091993af14261e984dec6'


def config():
    files = ['l1-45-extract.md', 'l145_extract.py', 'l145_run.py', 'test_l145.py']
    check(digest(Path('../synthesis-v144/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def compile_step(d, q, pair, sign, use, ties):
    w, row, col = dense_row(d)
    diff = (q[pair[:, 0]] - q[pair[:, 1]]).tocsr()
    g = np.zeros_like(w)
    g[row, col] = np.asarray(diff[row, d.indices]).ravel()
    g *= sign[:, None]
    ok = use & (g != 0.).any(1)
    delta = move(w, g, ties, budget(w))
    delta[~ok] = 0.
    code = d.copy()
    code.data += delta[row, col]
    return code, np.array([len(use), use.sum(), ok.sum()])


def run(small):
    from contextlib import chdir

    import torch

    from l115_run import inputs

    idle()
    db = prepare()
    keys, questions, titles = texts(db)
    with chdir('../exchange-v115'):
        src, _, _, _, _ = inputs()
    ix = db['dual']
    idx = np.unique(ix)
    target = np.full(len(keys), np.nan)
    target[idx], _ = dense_tables(keys[idx])
    frozen = db['sem'] + db['bm']
    scores = {k: np.full(len(keys), np.nan) for k in ('learned', *MODES)}
    counts = {k: np.zeros(3, int) for k in scores}
    scores['frozen'] = frozen
    texts_sha = {}
    idle()
    model, tok = load_model()
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    for block in np.unique(db['block'][ix[:, 0]]):
        rect = ix[db['block'][ix[:, 0]] == block]
        held = np.unique(rect)
        di = np.unique(keys[held, 1])
        qi = np.unique(keys[held, 0])
        peer, pair = privileged(rect, keys, qi, di, block)
        mapping = dict(zip(map(tuple, keys[held]), held))
        a = np.arange(len(peer))
        order = np.column_stack([np.array([mapping[i, j] for i, j in zip(qi[pair[:, s]], di[p])])
                                 for s, p in [(0, a), (0, peer), (1, peer), (1, a)]])
        y = np.sign(margins(target, order).sum(1))
        active = (y != 0.) & (margins(frozen, order) * y[:, None] <= 0.).any(1)
        views = plan([titles[j] for j in di], questions, peer, qi[pair], y, 14501 + block)
        strings = sorted({s for v in views.values() for pair_text in v for s in pair_text if s})
        texts_sha[str(block)] = [len(strings), fingerprint(strings)]
        positions = {v: j for j, v in enumerate(strings)}
        q = encode(strings, model, tok)
        d = db['docs'][di].astype(float)
        ties = np.random.default_rng(SEED + 10 + block).random((len(di), np.diff(d.indptr).max()))
        test = np.column_stack((keys[held, 0], np.searchsorted(di, keys[held, 1])))
        for mode in counts:
            if mode == 'learned':
                code, count = compile_step(d, src[0][0].astype(float), qi[pair], y, active, ties)
            else:
                selected = np.array([[positions.get(v, -1) for v in line] for line in views[mode]])
                use = active & (selected >= 0).all(1)
                code, count = compile_step(d, q, selected.clip(min=0), y, use, ties)
            counts[mode] += count
            scores[mode][held] = match(src[0][0], code, test) + db['bm'][held]
        print(block, counts['own'])
    check(counts['own'][1] == counts['random'][1], 'Exposure drift')
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in scores.items()}
    base = polarity(m['frozen'])
    detail = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
    result = compare(m, g, db['links'], True)
    if not small:
        check(result['arms']['learned']['wins'] == 3837 and counts['learned'][2] == 3446,
              'Privileged replay drift')
    print({k: round(v['mean'] * 100, 4) for k, v in result['arms'].items()})
    return dict(dual=result, detail=detail, stats={k: v.tolist() for k, v in counts.items()},
                texts=texts_sha, peak=torch.cuda.max_memory_allocated())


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
