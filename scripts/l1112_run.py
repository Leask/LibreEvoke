"""Isolate cross-atom direction transfer in the original query response."""

import argparse
from contextlib import chdir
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
from l1105_portable import canonical
from l1109_jointgrad import gradient
from l1110_responsemap import SEED, actions, aggregate, alignment, responses, ridge
from l1110_run import sources
from l1112_crossatom import ARMS, HEADS, SEED as MIX, TRANSFER, basis, choose, operator
from l1112_crossatom import evidence as independent
from l1112_crossatom import partial, pressure, screen, shuffled

PARENT = '7a68fb26dd40b754e7f6691b1ee02a2d82fb932679a70f73659bbdc8a6315d84'
PRIOR = '56b69335a71f79d4bece779b42065de03d5b1acd8fe753b7cb5fdd48ea53c6a9'


def config():
    files = ['l1-112-crossatom.md', 'l1112_crossatom.py', 'l1112_run.py', 'test_l1112.py']
    check(digest(Path('../unitresponse-v1111/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../responsemap-v1110/results/fit.json')) == PRIOR, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, prior=PRIOR, penalty=1., seed=SEED, mix=MIX, transfer=list(TRANSFER))


def run(small):
    with chdir('../responsemap-v1110'):
        ref = receipt('fit')['scores']['history']
    proj = basis(dictionary()[0].numpy())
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
    details, rest = [], []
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
        order = shuffled(train_df, MIX + int(fold))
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
            if not j:
                outputs, other = operator(kernel, y, slots[selected], proj, perm, order)
            else:
                bias, off = pressure(kernel, y, slots[selected], proj, perm, outputs[1])
        combined = (*outputs[:3], bias, *outputs[3:], *other, off)
        pred = np.stack(combined, axis=1)
        width = len(HEADS) + len(TRANSFER)
        check(pred.shape == (len(selected), width, slots.shape[1]), 'Head order')
        picks = {k: [[] for _ in range(q.shape[0])] for k in ARMS}
        frozen = []
        for i, p in zip(selected, pred, strict=True):
            u, v, g = actions(p, weight_out[i], weight[i], train_df, cols[i], extra[i])
            g, cross = g[:len(HEADS)], g[len(HEADS):]
            chosen = choose(u, v, g, train_df, extra[i])
            for arm in ARMS:
                picks[arm][i] = chosen[arm]
            frozen.append((i, u, v, g, cross))
        block, diag = [], []
        for i, u, v, g, cross in frozen:
            rows = strict[fetch(i)]
            check(held[rows].all(), 'Mixed query')
            gold = gradient(rows, base, x, z, u, v, scale)[0]
            group = db['group'][np.searchsorted(qi, i)]
            diag.append((group, partial(cross, g[1], gold, u)))
            block.append((group, alignment(g, gold, u)))
        records.extend(block)
        details.extend(diag)
        if fold:
            outside.extend(block)
            rest.extend(diag)
        hp = history[str(fold)] = dict(train=len(train), pairs=len(pairs), scale=float(scale),
                                      check=max(errors), nnz=coverage, stats=aggregate(block))
        hp['partial'] = aggregate(diag)
        hp['scramble'] = int((order != np.arange(len(order))).sum())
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
            for name, old in [('raw', 'learned'), ('prior', 'prior')]:
                check(counts[name] == ref[str(fold)]['counts'][key][old], 'L1.110 replay')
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
    reduced, tail = aggregate(details), aggregate(rest)
    gate = None
    if not small:
        large = summary(db, paired, scores, db['block'] == 0)
        gate = screen(full, other, tables, large['dual']['arms'], history)
        gate['transfer'] = independent(reduced, tail)
    return dict(history=history, tables=tables, full=full, outside=other, gate=gate,
                partial=reduced, tail=tail)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.112 Cross-atom evidence',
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
