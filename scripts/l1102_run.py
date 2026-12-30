"""Audit the stored policy without fitting on the audit outcomes."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l171_refit import audit
from l172_diagonal import dictionary
from l1100_run import reserve
from l1100_safeswap import rebuild
from l1101_oneswap import ARMS, context, decide, features
from l1101_run import target, tasks
from l1102_decision import decide as screen
from l1102_decision import measure, report

PARENT = '7ca53440d58656ce8e87fe2c3e81abb47471eba80c0f2d353ab2243f0912738d'


def config():
    files = ['l1-102-decision.md', 'l1102_decision.py', 'l1102_run.py', 'test_l1102.py']
    check(digest(Path('../oneswap-v1101/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX)


def run(small):
    with chdir('../oneswap-v1101'):
        ref = receipt('fit')['scores']['history']
    rows = []
    tables = {}
    db = prepare()
    original, paired, by = panel(db)
    q, d, keys, weak, cols, weight_out, x = study(db)
    qi, di = keys.T
    extra, weight = reserve(np.unique(original[:, 0]))
    basis, anchor, old = context(q, weak, extra, dictionary()[0].numpy())
    check(np.array_equal(old, cols), 'Action order')
    z = np.zeros((len(keys), 64))
    for start in range(0, len(keys), 2048):
        sl = slice(start, start + 2048)
        z[sl] = contribution(d, di[sl], extra[qi[sl]], weight[qi[sl]])
    row, dw, qw, role, _ = evidence(db)
    scores = {k: np.full(len(qi), np.nan) for k in (*ARMS, 'lexical')}
    _, first = np.unique(qi, return_index=True)
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.array(by[str(fold)]['learned']['weights'])
        lexical = predict(len(qi), row, dw, qw, role, w)
        base = lexical + db['sem']
        scores['lexical'][held] = base[held]
        train_d = d[np.unique(di[~held])]
        train_df = np.bincount(train_d.indices, minlength=d.shape[1])
        total = np.bincount(train_d.indices, train_d.data, minlength=d.shape[1])
        stats = train_df, total / train_df.clip(min=1)
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        source = ref[str(fold)]
        beta = np.asarray(source['beta'])
        bias = np.asarray(source['intercept'])
        picks = {k: [[] for _ in range(q.shape[0])] for k in ARMS}
        frozen = []
        for i in selected:
            a = features(i, cols, weight_out, extra, weight, stats, basis, anchor)
            if a is None:
                continue
            decision = decide(a, train_df, extra[i], beta, bias)
            for k in ARMS:
                picks[k][i] = decision[k]
            frozen.append((i, a[0], a[1], a[2] @ beta + bias))
        check(len(frozen) == source['eligible'], 'Eligible')
        for arm in ARMS:
            v = rebuild(q, weak, extra, weight, picks[arm], arm == 'remove')
            scores[arm][held] = match(v, d, keys[held]) + lexical[held]
        check(audit(db, paired, scores, held) == source['counts'], 'Ranking replay')

        # Only now invert the mask and inspect local outcomes on the held block.
        evaluation = tasks(db, paired, qi, base, ~held)
        part = []
        for i, u, v, pred in frozen:
            value = target(i, u, v, base, evaluation, x, z, ~held)
            part.append(((db['group'][first[i]], fold, len(u)), measure(u, pred, value)))
        sample = tables[str(fold)] = report(part)
        for arm in ('learned', 'permuted'):
            check(sample[arm]['active'] == source[arm]['active'], 'Activation drift')
        rows.extend(part)
        print(fold, sample['learned']['signs'], flush=True)
    tables['all'] = report(rows)
    tables['outside'] = report([r for r in rows if r[0][1] != 0])
    return dict(tables=tables, screen=screen(tables) if not small else None)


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
