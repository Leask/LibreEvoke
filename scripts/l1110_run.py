"""Train and score fold-local query response maps on historical FIT."""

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
from l198_sources import summary
from l1100_run import ordered, reserve
from l1100_safeswap import rebuild
from l1105_portable import canonical
from l1109_jointgrad import gradient
from l1110_responsemap import ARMS, SEED, actions, aggregate, alignment, choose
from l1110_responsemap import contract, pool, responses, ridge, screen

PARENT = '2874056a20b1305497b695351793efd04cd2cfa3418586ad673a9a60282f331e'
PRIOR = 'deda030f587a56d224d80d9dcc22ed37e151a1b3201a73d9176e9f95e579c002'


def config():
    files = ['l1-110-responsemap.md', 'l1110_responsemap.py', 'l1110_run.py', 'test_l1110.py']
    check(digest(Path('../jointgrad-v1109/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../origins-v1103/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, prior=PRIOR, penalty=1., seed=SEED)


def sources(ids, q, extra, weight):
    with chdir('../origins-v1103'):
        path = DATA / 'fit-query.npz'
        check(digest(path) == receipt('fit')['features']['query']['sha'], 'Origins')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['ids'], ids), 'Query order')
            slots, mass = z['slots'], z['weight']
            origin, h = z['origin'], z['h']
            check(np.array_equal(slots, np.column_stack((q.indices.reshape(-1, 64), extra))), 'Atoms')
            check(np.array_equal(mass, np.column_stack((q.data.reshape(-1, 64), weight))), 'Mass')
            live = mass > 0.
            check(np.array_equal(z['owners'][origin[live]], np.where(live)[0]), 'Owners')
    return pool(h, origin[:, :64], mass[:, :64])


def run(small):
    db = prepare()
    original, paired, by = panel(db)
    q, d, keys, weak, cols, weight_out, x = study(db)
    qi, di = keys.T
    check((qi[1:] >= qi[:-1]).all(), 'Query order')
    extra, weight = reserve(np.unique(original[:, 0]))
    feats = sources(np.unique(original[:, 0]), q, extra, weight)
    parts = (db['dual'], db['ordinary'], paired['agree'][0])
    strict, fetch = ordered(canonical(np.vstack([ix.reshape(-1, 2) for ix in parts])), qi)
    slots = np.column_stack((cols, extra))
    records, outside = [], []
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
        test_df = np.bincount(d[np.unique(di[held])].indices, minlength=d.shape[1])
        selected = np.unique(qi[held])
        train = np.unique(qi[~held])
        check(not np.intersect1d(selected, train).size, 'Crossed query')
        pairs = strict[~held[strict[:, 0]]]
        check(not held[pairs].any(), 'Fold leakage')
        scale = np.sqrt(np.mean(np.square(base[pairs[:, 0]] - base[pairs[:, 1]])))
        kernel = ridge(feats[train], feats[selected])
        perm = np.random.default_rng(SEED + int(fold)).permutation(len(train))
        pred = []
        coverage = []
        errors = []
        for j, y in enumerate(responses(pairs, base, qi, di, d, train, scale)):
            coverage.append(int(y.nnz))
            for ix in range(min(10, len(train))):
                i = train[ix]
                p = y[ix].toarray()[:, slots[i]]
                u, v, g = actions(p, weight_out[i], weight[i], train_df, cols[i], extra[i])
                direct = gradient(strict[fetch(i)], base, x, z, u, v, scale)[j]
                errors.append(float(np.abs(g[0] - direct).max(initial=0.)))
            out = contract(kernel, y, slots[selected], perm)
            pred.append(out if not j else out[:1])
        check(max(errors) < 1.e-8, 'Direct derivative')
        pred = np.vstack(pred).swapaxes(0, 1)
        check(pred.shape == (len(selected), 4, slots.shape[1]), 'Head order')
        picks = {k: [[] for _ in range(q.shape[0])] for k in ARMS}
        frozen = []
        for i, p in zip(selected, pred, strict=True):
            u, v, g = actions(p, weight_out[i], weight[i], train_df, cols[i], extra[i])
            chosen = choose(u, v, g, train_df, extra[i])
            for arm in ARMS:
                picks[arm][i] = chosen[arm]
            frozen.append((i, u, v, g))
        block = []
        for i, u, v, g in frozen:
            rows = strict[fetch(i)]
            check(held[rows].all(), 'Mixed query')
            gold = gradient(rows, base, x, z, u, v, scale)[0]
            group = db['group'][np.searchsorted(qi, i)]
            block.append((group, alignment(g, gold, u)))
        records.extend(block)
        if fold:
            outside.extend(block)
        hp = history[str(fold)] = dict(train=len(train), pairs=len(pairs), scale=float(scale),
                                      check=max(errors), nnz=coverage, stats=aggregate(block))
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
    full, other = aggregate(records), aggregate(outside)
    gate = None
    if not small:
        large = summary(db, paired, scores, db['block'] == 0)
        gate = screen(full, other, tables, large['dual']['arms'], history)
    return dict(history=history, tables=tables, full=full, outside=other, gate=gate)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.110 Query-only signed response',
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
