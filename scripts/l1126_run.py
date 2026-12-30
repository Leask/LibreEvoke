"""Interaction-only grid credit."""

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
from l1126_cycles import ARMS, SEED, anchored, arms

PARENT = '87fdc95f56936928df20e59f8eee05dcfc0da7fbe4b217abccc494d500296c94'
PRIOR = '2d97bae16a40d5f1861132e7a5f47eda827eb33b788f34a4d3cc46c2eefa23a1'


def config():
    files = ['l1-126-cycles.md', 'l1126_cycles.py', 'l1126_run.py', 'test_l1126.py']
    check(digest(Path('../radius-v1125/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../softcells-v1124/results/fit.json')) == PRIOR, 'Reference')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Grid')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                lexical=LEX, seed=SEED, arms=list(ARMS))


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, control, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../softcells-v1124'):
        prior = receipt('fit')['scores']
    scores = {name: np.full(len(keys), np.nan) for name in ARMS}
    history = {}
    hit = hits(q, d, keys)
    index = d.copy()
    index.data = np.arange(d.nnz)
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        p = pos[index[ids].data]
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        scores['lexical'][take] = (db['sem'] + lex)[take]
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        ref = stats(d, keys[~take, 1])
        before = prior['history'][label]
        h = np.asarray(before['models']['hard']['coef'])
        c = np.asarray(before['models']['both']['coef'])
        plain, hard, _ = encode(x, ref, h, p, response, 'hard')
        _, soft, _ = encode(x, ref, c, p, response, 'both')
        for k, mat in [('hard_grid', plain), ('hard', hard), ('soft', soft)]:
            scores[k][take] = lex[take] + match(q, mat, sub)
        z = design(hit, len(keys), ref, 'both')
        check(np.max(abs(z.sum(1) - db['sem'])) < 1.e-11, 'Cell drift')
        base = db['sem'] + lex
        matrices, graph = arms(db, keys, take, z, SEED + i)
        models = {}
        for key, changes in matrices.items():
            design_x = anchored(base, changes)
            coef, loss = grid_fit(design_x, db, {}, take, False)
            _, y, err = encode(x, ref, coef, p, response, 'both')
            scores[key][take] = lex[take] + match(q, y, sub)
            rows = db['ordinary']
            a, b = rows[~take[rows[:, 0]]].T
            target = changes @ (coef - 1.)
            actual = z @ (coef - 1.)
            change = actual[a] - actual[b]
            proxy = target[a] - target[b]
            den = max(float(change @ change), 1.e-30)
            models[key] = dict(coef=coef.tolist(), loss=loss, residual=err,
                               projected=float(proxy @ proxy) / den,
                               mismatch=float((proxy - change) @ (proxy - change)) / den)
        tables = evaluate(db, paired, scores, take)
        for task, panel in tables.items():
            origin = before['tables'][task]['arms']
            for key in ['lexical', 'hard_grid', 'hard', 'soft']:
                expected = origin['both' if key == 'soft' else key]
                check(panel['arms'][key] == expected, 'Reproduction')
        history[label] = dict(graph=graph, models=models, tables=tables)
        print(label, graph, tables['dual']['arms']['cycle'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    controls = ('lexical', 'hard_grid', 'hard', 'soft', 'shuffle', 'additive')
    gates = {'cycle': screen(tables, outside, 'cycle', controls)}
    return dict(history=history, tables=tables, outside=outside, screen=gates)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.126 Interaction-only grid credit',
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
