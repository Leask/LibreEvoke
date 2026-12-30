"""Disjoint preference transfer."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l127_router import match
from l149_role import predict
from l154_run import LEX
from l156_response import hits, stats
from l166_neighbors import train as grid_fit
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import design, encode, screen
from l1135_inject import ARMS, BASE, N, SEED, augment, prepare_extra, treatments

PARENT = '85d7c490e5fdfdaef8d25ab08b77ae77ec5305d04e9eddbb92432818ecd52926'
PRIOR = '2d97bae16a40d5f1861132e7a5f47eda827eb33b788f34a4d3cc46c2eefa23a1'
FROZEN = '31fd1c716bc76f5acd607604206c5bef13ea8786597ea8e24c1c0e591079663e'


def config():
    files = ['l1-135-inject.md', 'l1135_inject.py', 'l1135_run.py', 'test_l1135.py']
    check(digest(Path('../supervision-v1134/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../softcells-v1124/results/fit.json')) == PRIOR, 'Reference')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Grid')
    check(digest(Path('../anchorbank-v1132/results/fit.json')) == FROZEN, 'Frozen data')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                lexical=LEX, arms=list(ARMS), count=N, seed=SEED, frozen=FROZEN)


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, control, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../softcells-v1124'):
        prior = receipt('fit')['scores']
    hit = hits(q, d, keys)
    extra, k = prepare_extra()
    scores = {name: np.full(len(keys), np.nan) for name in ARMS}
    history = {}
    index = d.copy()
    index.data = np.arange(d.nnz)
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        which, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        scores['lexical'][take] = (db['sem'] + lex)[take]
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        ref = stats(d, keys[~take, 1])
        before = prior['history'][label]
        c = np.asarray(before['models']['hard']['coef'])
        plain, hard, _ = encode(d[which], ref, c, pos[index[which].data], response, 'hard')
        for name, mat in [('hard_grid', plain), ('hard', hard)]:
            scores[name][take] = lex[take] + match(q, mat, sub)
        c = np.asarray(before['models']['both']['coef'])
        y = d[which]
        p = pos[index[which].data]
        _, soft, _ = encode(y, ref, c, p, response, 'both')
        scores['soft'][take] = lex[take] + match(q, soft, sub)
        models = {}
        z = np.column_stack([lex, design(hit, len(keys), ref, 'both')])
        check(np.max(abs(z.sum(1) - db['sem'] - lex)) < 1.e-11, 'Baseline')
        for key, sample, chosen in treatments(db, keys, take, i, z, ref, w, extra, k):
            x, task, omit, hp = augment(z, db, take, sample, chosen, k)
            coef, loss = grid_fit(x, task, {}, omit, False)
            _, v, err = encode(y, ref, coef, p, response, 'both')
            scores[key][take] = lex[take] + match(q, v, sub)
            hp['moved'] = float(abs(v.data.astype(float) - soft.data).sum() / soft.data.sum(dtype=float))
            models[key] = dict(coef=coef.tolist(), loss=loss, residual=err, **hp)
        tables = evaluate(db, paired, scores, take)
        for name, panel in tables.items():
            origin = before['tables'][name]['arms']
            for key in BASE:
                expected = origin['both' if key == 'soft' else key]
                check(panel['arms'][key] == expected, 'Reproduction')
        history[label] = dict(models=models, tables=tables)
        print(label, tables['dual']['arms']['source_a'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    gates = {}
    for suffix in 'ab':
        name = 'source_' + suffix
        gates[name] = screen(tables, outside, name, BASE + ('recycle', 'null_' + suffix))
    return dict(history=history, tables=tables, outside=outside, screen=gates,
                passed=all(g['passed'] for g in gates.values()))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.135 Disjoint preference transfer',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary', 'agree'):
            for key, stats in report['tables'][name]['arms'].items():
                value = stats[0][1]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
