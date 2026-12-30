"""Contrast semantic posting roles with untouched and calibrated lexical scores."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l127_router import match
from l147_run import evaluate
from l149_role import predict
from l149_run import evidence
from l153_run import identity
from l154_semantic import adjust, permute, proportions, train

PARENT = '7eed0b832edcbfb2966b199f70f384fbb07b4a2f248a0a2492bc78d04f5f476c'
LEX = '3938e5196b817613bfc593442f39f1a003226a68948b3a84e646ce996839f14b'
SEED = 15401


def config():
    files = ['l1-54-semantic.md', 'l154_semantic.py', 'l154_run.py', 'test_l154.py']
    check(digest(Path('../locator-v153/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED, lexical=LEX)


def data(db):
    with chdir('../locator-v153'):
        old = receipt('fit')
        path = DATA / 'fit.npz'
        check(old['results']['eligible'] and old['data'] == digest(path), 'Peak gates')
        with np.load(path, allow_pickle=False) as z:
            ids, role = z['ids'], z['roles']
    with chdir('../exchange-v115'):
        src, _, raw, _, _ = inputs()
    keys, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(ids, np.unique(keys[:, 1])), 'Products')
    doc = db['docs'][ids]
    check(identity(doc) == old['doc'], 'Document fingerprint')
    keys[:, 1] = np.searchsorted(ids, keys[:, 1])
    q = src[0][0]
    check(np.allclose(match(q, doc, keys), db['sem'], atol=1.e-12, rtol=0.), 'Scores')
    return q, doc, role, keys


def derivatives(q, doc, keys, role):
    props = proportions(doc, role)
    z = np.zeros((len(keys), 3))
    for start in range(0, len(keys), 1024):
        i, d = keys[start:start + 1024].T
        block = doc[d].astype(float)
        row = np.repeat(np.arange(len(d)), np.diff(block.indptr))
        original = doc.indptr[d[row]] + np.arange(block.nnz) - block.indptr[row]
        val = block.data * np.asarray(q[i[row], block.indices]).ravel()
        local = role[original]
        mapped = np.bincount(row, val * (local < 3), minlength=len(d))
        for k in range(3):
            y = np.bincount(row, val * (local == k), minlength=len(d))
            z[start:start + len(d), k] = (y - mapped * props[d, k]) / 16.
    return z


def lexical(db, small):
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        by = receipt('fit')['scores']['history']
    row, doc, q, role, _ = evidence(db)
    score = np.full(len(db['ids']), np.nan)
    for block in ([1] if small else np.unique(db['block'])):
        w = np.array(by[str(block)]['learned']['weights'])
        held = db['block'] == block
        score[held] = predict(len(score), row, doc, q, role, w)[held]
    return score


def run(small):
    db = prepare()
    q, doc, role, keys = data(db)
    words = lexical(db, small)
    base = db['bm'] + db['sem']
    scores = dict(frozen=base, lexical=words + db['sem'])
    random = permute(doc.indptr, role, SEED)
    z, noise = [derivatives(q, doc, keys, r) for r in (role, random)]
    combined = np.full(len(base), np.nan)
    history = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        hp = history[str(block)] = {}
        selected, rows = np.unique(keys[held, 1], return_inverse=True)
        d = doc[selected]
        local = np.column_stack([keys[held, 0], rows])
        r = np.repeat(np.arange(len(selected)), np.diff(d.indptr))
        at = doc.indptr[selected[r]] + np.arange(d.nnz) - d.indptr[r]
        for k in ('learned', 'shuffled', 'joint', 'permuted', 'opposite'):
            if k in ('permuted', 'opposite'):
                w, log = np.array(hp['learned']['weights']), {}
            else:
                w, log = train(base, noise if k == 'shuffled' else z, db, held, k == 'joint')
            mix = k in ('shuffled', 'permuted')
            labels = (random if mix else role)[at]
            x, stats = adjust(d, labels, proportions(d, labels), w, k == 'opposite')
            y = match(q, x, local)
            direct = db['sem'][held] + (noise if mix else z)[held] @ (-w if k == 'opposite' else w)
            err = float(np.abs(y - direct).max())
            check(err < .001, 'Unstable quantization')
            hp[k] = dict(weights=w.tolist(), error=err, **stats, **log)
            if k not in scores:
                scores[k] = np.full(len(base), np.nan)
            scores[k][held] = y + db['bm'][held]
            if k == 'learned':
                combined[held] = y + words[held]
        print(block, hp['learned'])
    scores['combined'] = combined
    result = evaluate(db, scores, small)
    extra = {}
    for name in ('dual', 'ordinary'):
        ix = db[name]
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        m = {a: margins(scores[b], ix) for a, b in [('learned', 'combined'), ('frozen', 'lexical')]}
        extra[name] = compare(m, db['group'][ix[:, 0]], db['links'], name == 'dual')
        if not small:
            check(extra[name]['arms']['frozen']['wins'] == (3047 if name == 'dual' else 322995),
                  'Lexical handoff')
    return dict(result, history=history, incremental=extra)


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.54 Semantic role transfer',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
            for key, stats in report[name]['arms'].items():
                value = stats['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
