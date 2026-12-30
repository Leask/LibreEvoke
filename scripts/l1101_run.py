"""Learn one query support decision on other blocks."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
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
from l198_sources import summary
from l1100_run import ordered, reserve
from l1100_safeswap import rebuild
from l1101_oneswap import ARMS, SEED, context, decide, features, fit, utility

PARENT = 'd4bc78763be25b4081fd12b37e4f6502ed6f010d9dc80cdbbe9f20c702b2e07e'


def config():
    files = ['l1-101-oneswap.md', 'l1101_oneswap.py', 'l1101_run.py', 'test_l1101.py']
    check(digest(Path('../safeswap-v1100/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, penalty=.01, seed=SEED)


def tasks(db, paired, qi, base, held):
    out = []
    for ix in (db['dual'], db['ordinary'], paired['agree'][0]):
        ix = ix[~held[ix[:, 0]]]
        check(not held[ix].any(), 'Linked target')
        rows, lookup = ordered(ix, qi)
        l, r = rows.T
        partner = None
        if ix.shape[1] == 4:
            partner = (base[l] - base[r]).reshape(-1, 2)[:, ::-1].ravel()
        out.append((rows, lookup, partner))
    return out


def target(i, u, v, base, tasks, old, new, held):
    values = []
    for rows, lookup, partner in tasks:
        idx = lookup(i)
        check(not held[rows[idx]].any(), 'Label exposure')
        side = None if partner is None else partner[idx]
        values.append(utility(base, rows[idx], side, old, new, u, v))
    return (values[0].sum(0) + values[1][0] + values[2][0]) * .25


def run(small):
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
    history = {}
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
        test_df = np.bincount(d[np.unique(di[held])].indices, minlength=d.shape[1])
        selected = np.unique(qi[held])
        check(not np.intersect1d(selected, qi[~held]).size, 'Crossed query')
        source = tasks(db, paired, qi, base, held)
        samples = []
        for i in np.unique(qi[~held]):
            a = features(i, cols, weight_out, extra, weight, stats, basis, anchor)
            if a is not None:
                y = target(i, *a[:2], base, source, x, z, held)
                samples.append((a[2], y))
        beta, intercept, supply = fit(samples)
        seen = len(samples)
        del samples, source
        picks = {k: [[] for _ in range(q.shape[0])] for k in ARMS}
        eligible = different = 0
        for i in selected:
            a = features(i, cols, weight_out, extra, weight, stats, basis, anchor)
            if a is None:
                continue
            eligible += 1
            actions = decide(a, train_df, extra[i], beta, intercept)
            different += int(actions['learned'] != actions['neighbor'])
            for k in picks:
                picks[k][i] = actions[k]
        hp = history[str(fold)] = dict(beta=beta.tolist(), intercept=intercept.tolist(),
                                      supply=supply, seen=seen, eligible=eligible, different=different)
        for arm in ARMS:
            v = rebuild(q, weak, extra, weight, picks[arm], arm == 'remove')
            scores[arm][held] = match(v, d, keys[held]) + lexical[held]
            now, prior = v[selected].indices, q[selected].indices
            sizes = np.array(list(map(len, picks[arm])))
            check(sizes.max() <= 1, 'Move count')
            hp[arm] = dict(active=int((sizes > 0).sum()),
                           train=int(train_df[now].sum() - train_df[prior].sum()),
                           test=int(test_df[now].sum() - test_df[prior].sum()),
                           original=int(test_df[prior].sum()))
            check(hp[arm]['train'] <= 0, 'DF')
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = summary(db, paired, scores, mask)
    for ix, name in [(db['dual'], 'dual'), (db['ordinary'], 'ordinary'), (paired['agree'][0], 'agree')]:
        ix = ix[mask[ix[:, 0]]]
        results = {}
        for arm, score in scores.items():
            results[arm] = (score[ix[:, ::2]] > score[ix[:, 1::2]]).all(1)
        old = results['lexical']
        tables[name]['changes'] = {k: [int((v & ~old).sum()), int((~v & old).sum())]
                                   for k, v in results.items()}
    return dict(history=history, tables=tables)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.101 Query support selection',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
            for key, stats in report['tables'][name]['arms'].items():
                value = stats[2]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
