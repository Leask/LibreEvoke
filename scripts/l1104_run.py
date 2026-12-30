"""Compare peak provenance with equally wide static evidence."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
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
from l1100_run import reserve
from l1100_safeswap import rebuild
from l1101_oneswap import SEED, context, decide, features, fit
from l1101_run import target, tasks
from l1104_peakchoice import ARMS, HEADS, SEED as MISPLACE, augment
from l1104_peakchoice import evidence as peaks

PARENT = 'deda030f587a56d224d80d9dcc22ed37e151a1b3201a73d9176e9f95e579c002'
PRIOR = '7ca53440d58656ce8e87fe2c3e81abb47471eba80c0f2d353ab2243f0912738d'


def config():
    files = ['l1-104-peakchoice.md', 'l1104_peakchoice.py', 'l1104_run.py', 'test_l1104.py']
    check(digest(Path('../origins-v1103/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../oneswap-v1101/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, prior=PRIOR, penalty=.01, seed=SEED, misplace=MISPLACE)


def sources(ids, q, weak, extra, weight, basis):
    with chdir('../origins-v1103'):
        path = DATA / 'fit-query.npz'
        check(digest(path) == receipt('fit')['features']['query']['sha'], 'Origins')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['ids'], ids), 'Query order')
            slots, mass = z['slots'], z['weight']
            origin, stats, h = z['origin'], z['stats'], z['h']
            check(np.array_equal(slots, np.column_stack((q.indices.reshape(-1, 64), extra))), 'Atoms')
            check(np.array_equal(mass, np.column_stack((q.data.reshape(-1, 64), weight))), 'Mass')
            live = mass > 0.
            check(np.array_equal(z['owners'][origin[live]], np.where(live)[0]), 'Owners')
    return [peaks(i, weak[i], slots[i], mass[i], origin[i], stats[i], h, basis)
            for i in range(len(ids))]


def run(small):
    with chdir('../oneswap-v1101'):
        ref = receipt('fit')['scores']['history']
    db = prepare()
    original, paired, by = panel(db)
    q, d, keys, weak, cols, weight_out, x = study(db)
    qi, di = keys.T
    extra, weight = reserve(np.unique(original[:, 0]))
    basis, anchor, old = context(q, weak, extra, dictionary()[0].numpy())
    check(np.array_equal(old, cols), 'Action order')
    cache = sources(np.unique(original[:, 0]), q, weak, extra, weight, basis)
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
                samples.append((i, a, y))
        prev = ref[str(fold)]
        heads = {}
        for name in HEADS:
            beta, bias, supply = fit([(augment(a, cache[i][name])[2], y) for i, a, y in samples])
            check(supply == prev['supply'], 'Training labels')
            heads[name] = (beta, bias)
        seen = len(samples)
        del samples, source
        picks = {k: [[] for _ in range(q.shape[0])] for k in ARMS}
        eligible = different = 0
        distinct = dict.fromkeys((*HEADS[1:], 'baseline'), 0)
        for i in selected:
            a = features(i, cols, weight_out, extra, weight, stats, basis, anchor)
            if a is None:
                continue
            eligible += 1
            actions = {}
            for name in HEADS:
                grid = augment(a, cache[i][name])
                choice = decide(grid, train_df, extra[i], *heads[name])
                if name == 'learned':
                    actions.update(choice)
                else:
                    actions[name] = choice['learned']
            actions['baseline'] = decide(a, train_df, extra[i], np.asarray(prev['beta']),
                                         np.asarray(prev['intercept']))['learned']
            for name in distinct:
                distinct[name] += int(actions[name] != actions['learned'])
            different += int(actions['learned'] != actions['neighbor'])
            for k in picks:
                picks[k][i] = actions[k]
        weights = {name: [b.tolist(), c.tolist()] for name, (b, c) in heads.items()}
        hp = history[str(fold)] = dict(heads=weights, distinct=distinct, supply=supply,
                                      seen=seen, eligible=eligible, different=different)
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
        for key, counts in hp['counts'].items():
            check(np.array_equal(counts['baseline'], prev['counts'][key]['learned']), 'Baseline replay')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.104 Query candidate peak evidence',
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
