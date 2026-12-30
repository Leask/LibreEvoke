"""Off graph reference transfer."""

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
from l1133_supply import ARMS, BASE, EXTERNAL, INTERNAL, N, SEED, changes, external, local

PARENT = '31fd1c716bc76f5acd607604206c5bef13ea8786597ea8e24c1c0e591079663e'
PRIOR = '2d97bae16a40d5f1861132e7a5f47eda827eb33b788f34a4d3cc46c2eefa23a1'


def config():
    files = ['l1-133-supply.md', 'l1133_supply.py', 'l1133_run.py', 'test_l1133.py']
    check(digest(Path('../anchorbank-v1132/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../softcells-v1124/results/fit.json')) == PRIOR, 'Reference')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Grid')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                lexical=LEX, arms=list(ARMS), count=N, seed=SEED)


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, control, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../softcells-v1124'):
        prior = receipt('fit')['scores']
    hit = hits(q, d, keys)
    fixed = external()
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
        for k, mat in [('hard_grid', plain), ('hard', hard)]:
            scores[k][take] = lex[take] + match(q, mat, sub)
        c = np.asarray(before['models']['both']['coef'])
        y = d[which]
        p = pos[index[which].data]
        _, soft, _ = encode(y, ref, c, p, response, 'both')
        scores['soft'][take] = lex[take] + match(q, soft, sub)
        models = {}
        inputs = {**local(d, keys, take, i), **fixed}
        for key, (reference, context) in inputs.items():
            z = design(hit, len(keys), reference, 'both')
            check(np.max(abs(z.sum(1) - db['sem'])) < 1.e-11, 'Cell drift')
            coef, loss = grid_fit(np.column_stack([lex, z]), db, {}, take, False)
            _, v, err = encode(y, reference, coef, p, response, 'both')
            check(v.nnz == y.nnz and np.array_equal(v.indices, y.indices), 'Posting support')
            scores[key][take] = lex[take] + match(q, v, sub)
            hp = dict(reference=context, coef=coef.tolist(), loss=loss, residual=err)
            hp['moved'] = float(abs(v.data.astype(float) - soft.data).sum() / soft.data.sum(dtype=float))
            hp['encoded'] = int(v.nnz)
            hp['train'] = int((~take).sum())
            hp['test'] = int(take.sum())
            hp['train_hits'] = int((~take[hit[0]]).sum())
            hp['test_hits'] = int(take[hit[0]].sum())
            models[key] = hp
        tables = evaluate(db, paired, scores, take)
        for task, panel in tables.items():
            origin = before['tables'][task]['arms']
            for key in BASE:
                expected = origin['both' if key == 'soft' else key]
                check(panel['arms'][key] == expected, 'Reproduction')
        history[label] = dict(models=models, tables=tables)
        print(label, tables['dual']['arms']['external_a'], flush=True)
    mask = np.isfinite(scores['lexical'])
    other = mask & (db['block'] != 0)
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, other)
    gates = {k: screen(tables, outside, k, BASE + INTERNAL) for k in EXTERNAL}
    report = dict(all=changes(db, paired, scores, mask), outside=changes(db, paired, scores, other))
    stable = all(x['external'][k] < x['internal'][k] for block in report.values()
                 for x in block.values() for k in ('switched', 'rms'))
    return dict(history=history, tables=tables, outside=outside, screen=gates,
                drift=report, stable=stable, passed=all(g['passed'] for g in gates.values()))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.133 Off graph reference transfer',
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
