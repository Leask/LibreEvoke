"""Check aggregate-preserving optimization on matched preferences."""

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
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import design, encode, screen
from l1135_inject import N, SEED, augment, prepare_extra, treatments
from l1136_even import compare, controls, identity
from l1138_guarded import ARMS, PRIOR_ARMS, fit, motion, protect, references

PARENT = '92553d415c6d3305339e2fe17d174c8a87621695c355078af85b4a0f83b93b65'
METRIC = '3445c2d621a80bc3a700b40cf5d287a78411dcadd1280db031601f74b7b06b13'
CENSUS = '85d7c490e5fdfdaef8d25ab08b77ae77ec5305d04e9eddbb92432818ecd52926'
PRIOR = '2d97bae16a40d5f1861132e7a5f47eda827eb33b788f34a4d3cc46c2eefa23a1'
FROZEN = '31fd1c716bc76f5acd607604206c5bef13ea8786597ea8e24c1c0e591079663e'


def config():
    files = ['l1-138-guarded.md', 'l1138_guarded.py', 'l1138_run.py', 'test_l1138.py']
    check(digest(Path('../even-v1136/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../contrast-v1137/results/fit.json')) == METRIC, 'Metric')
    check(digest(Path('../supervision-v1134/results/fit.json')) == CENSUS, 'Census')
    check(digest(Path('../softcells-v1124/results/fit.json')) == PRIOR, 'Reference')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Grid')
    check(digest(Path('../anchorbank-v1132/results/fit.json')) == FROZEN, 'Frozen data')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, metric=METRIC, census=CENSUS, prior=PRIOR, context=DOC, control=CONTROL,
                lexical=LEX, arms=list(ARMS), count=N, seed=SEED, frozen=FROZEN)


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, control, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../softcells-v1124'):
        prior = receipt('fit')['scores']
    with chdir('../even-v1136'):
        previous = receipt('fit')['scores']['history']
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
        ref_grid, soft, _ = encode(d, ref, c, pos, response, 'both')
        soft_score = match(q, soft, keys)
        grid_score = match(q, ref_grid, keys)
        scores['soft'][take] = lex[take] + soft_score[take]
        del ref_grid, soft
        y, p = d[which], pos[index[which].data]
        models = {}
        z = np.column_stack([lex, design(hit, len(keys), ref, 'both')])
        check(np.max(abs(z.sum(1) - db['sem'] - lex)) < 1.e-11, 'Baseline')
        eq, tools = protect(z, db, take, c)
        for arm, sample, pairs in treatments(db, keys, take, i, z, ref, w, extra, k):
            for key, chosen, count in controls(arm, pairs, k):
                x, task, omit, hp = augment(z, db, take, sample, chosen, count)
                saved = previous[label]['models'][key]
                check(all(saved[a] == b for a, b in hp.items()), 'Selection mismatch')
                coef = np.asarray(saved['coef'])
                loss = saved['loss']
                point = sample @ np.r_[1., coef]
                hp['error'] = identity(point[pairs[:, 0]] - point[pairs[:, 1]])
                _, v, err = encode(y, ref, coef, p, response, 'both')
                scores[key][take] = lex[take] + match(q, v, sub)
                models[key] = dict(coef=coef.tolist(), loss=loss, residual=err, **hp)
                if not arm.startswith('source_'):
                    continue
                name = 'guard_' + key
                coef, record = fit(x, task, omit, eq, c, loss)
                plain, mat, err = encode(d, ref, coef, pos, response, 'both')
                val = match(q, mat, keys)
                scores[name][take] = lex[take] + val[take]
                change = motion(tools, coef - c, match(q, plain, keys) - grid_score, val - soft_score)
                models[name] = dict(coef=coef.tolist(), fit=record, residual=err, change=change, **hp)
                del plain, mat
        tables = evaluate(db, paired, scores, take)
        for name, panel in tables.items():
            origin = previous[label]['tables'][name]['arms']
            for key in PRIOR_ARMS:
                check(panel['arms'][key] == origin[key], 'Previous table')
        history[label] = dict(models=models, tables=tables)
        print(label, tables['dual']['arms']['guard_source_a'], flush=True)
    mask = np.isfinite(scores['lexical'])
    other = mask & (db['block'] != 0)
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, other)
    gates = {}
    for suffix in 'ab':
        name = 'guard_source_' + suffix
        gates[name] = screen(tables, outside, name, references(suffix))
    active = {k[6:]: v for k, v in scores.items() if k.startswith('guard_')}
    pairs = dict(all=compare(db, paired, active, mask), outside=compare(db, paired, active, other))
    return dict(history=history, tables=tables, outside=outside, screen=gates, pairs=pairs)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.138 Guarded soft grid',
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
