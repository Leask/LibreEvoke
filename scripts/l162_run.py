"""Estimate query-only posting damage with outer-family isolation."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l147_run import evaluate
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l161_shingle import cost
from l162_prune import ARMS, changes, choose, contribution as gather, features, learn, prune, weak

PARENT = '903153e68214350426e2747f805f279ed12aa85d84a72ccdd201ca9c3f69f5c3'
SEED = 16201


def config():
    files = ['l1-62-prune.md', 'l162_prune.py', 'l162_run.py', 'test_l162.py']
    check(digest(Path('../shingle-v161/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, seed=SEED)


def study(db):
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    ordered = weak(q)
    cols, weight = [np.take_along_axis(v.reshape(-1, 64), ordered, axis=1)
                    for v in (q.indices, q.data)]
    qi, di = keys.T
    contribution = np.empty((len(keys), 16))
    for start in range(0, len(keys), 2048):
        sl = slice(start, start + 2048)
        contribution[sl] = gather(d, di[sl], cols[qi[sl]], weight[qi[sl]])
    return q, d, keys, ordered, cols, weight, contribution


def run(small):
    db = prepare()
    q, d, keys, ordered, cols, weight, contribution = study(db)
    qi, di = keys.T
    row, dw, qw, role, _ = evidence(db)
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        prior = receipt('fit')['scores']['history']
    scores = dict(frozen=db['sem'] + db['bm'])
    n, nq = len(qi), q.shape[0]
    history = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        train = np.zeros(nq, bool)
        train[qi[~held]] = True
        check(not train[qi[held]].any(), 'Training query leak')
        w = np.array(prior[str(block)]['learned']['weights'])
        lex = predict(n, row, dw, qw, role, w)
        base = db['sem'] + lex
        scores.setdefault('lexical', np.full(n, np.nan))[held] = base[held]
        freq, raw = features(cols, weight, d[np.unique(di[~held])])
        y, counts = changes(db, qi, nq, base, contribution, held)
        u, z, seen = learn(raw, cols, train, y)
        seed = SEED + int(block)
        rng = np.random.default_rng(seed)
        shuffled = rng.permuted(y, axis=1)
        noise = learn(raw, cols, train, shuffled)[0]
        iq, idoc = np.unique(qi[held]), np.unique(di[held])
        models = dict(learned=u[iq], maximum=freq[iq], uniform=None, shuffled=noise[iq],
                      smooth=z[iq], reverse=-u[iq])
        selected, choices = choose(freq[iq], models, seed)
        # Never feed the privileged labels into student training or tie-breaking.
        oracle = changes(db, qi, nq, base, contribution, ~held)[0]
        selected['oracle'] = choose(freq[iq], dict(oracle=oracle[iq]), seed)[0]['oracle']
        check(set(selected) == set(ARMS), 'Missing arm')
        scan = dict(original=cost(q[iq], d[idoc]))
        hp = history[str(block)] = dict(scan=scan, targets=counts, queries=len(iq),
                                       nonzero=int(np.count_nonzero(y)), seen=int(np.sum(seen[iq] > 0)),
                                       choices=np.quantile(choices, [0., .5, 1.]).tolist())
        for k, proposal in selected.items():
            local = prune(q[iq], ordered[iq], proposal)
            scan[k] = cost(local, d[idoc])
            pair = np.column_stack([np.searchsorted(iq, qi[held]), di[held]])
            sem = match(local, d, pair)
            cut = np.take_along_axis(contribution[held], proposal[pair[:, 0]], axis=1)
            check(np.allclose(sem, db['sem'][held] - cut.sum(1), atol=1.e-12, rtol=0.), 'Replay')
            scores.setdefault(k, np.full(n, np.nan))[held] = sem + lex[held]
        print(block, hp)
    report = evaluate(db, scores, small)
    if not small:
        for task, expected in [('dual', 3047), ('ordinary', 322995)]:
            check(report[task]['arms']['lexical']['wins'] == expected, 'Lexical drift')
    return dict(report, history=history)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.62 Query posting cost',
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
