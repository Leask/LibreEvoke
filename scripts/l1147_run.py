"""Train the common descent residual and matched controls only on historical FIT."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l127_router import match
from l149_role import predict
from l154_run import LEX
from l156_response import hits, stats
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import encode
from l1138_run import PRIOR
from l1147_cone import ARMS, LENGTH, STEPS, TRAIN, encode_response, linear_map
from l1147_cone import risk, screen, tasks, train

INPUTS = {
    'commonpath-v1146': '660d26482a3eb38bed7f90da096f4a0493d4d88bd8b2a713caf65b1a90da4d85',
    'softcells-v1124': PRIOR,
    'gate-v168': DOC,
    'neighbors-v166b': CONTROL,
    'calibrated-v150': LEX,
}


def config():
    files = ['l1-147-cone.md', 'l1147_cone.py', 'l1147_run.py', 'test_l1147.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, steps=STEPS, length=LENGTH, arms=list(ARMS))


def fit_arms(features, response, m, keep, base, terms, scale):
    hs, _, owner, _, perm, _ = features
    matrix = m.multiply(keep[:, None]).tocsr()
    matrix.eliminate_zeros()
    ids = np.unique(matrix.indices)
    a = matrix[:, ids]
    check(len(ids) > 0 and a.nnz == matrix.nnz, 'Jacobian')
    rec, heads = {}, {}
    for name in TRAIN:
        idx = perm[ids] if name == 'shuffle' else ids
        check(torch.equal(owner[ids], owner[idx]), 'Permutation leakage')
        v, rec[name] = train(hs[idx], response[ids], a, base, terms, scale, name == 'mean')
        heads[name] = v
        print(name, round(rec[name]['norm'], 6), flush=True)
    heads['reverse'] = -heads['cone']
    return heads, rec


def verify_rounding(matrix, d, bound, prediction, actual):
    error = abs(actual - prediction)
    check(np.all(error <= .0005 * abs(prediction) + bound + 1.e-10), 'FP16 mismatch')
    check(np.array_equal(matrix.indices, d.indices) and np.array_equal(matrix.indptr, d.indptr),
          'Changed support')
    return float(error.max())


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    prior = json.loads(Path('../softcells-v1124/results/fit.json').read_text())['scores']['history']
    hit = hits(q, d, keys)
    bound = np.bincount(hit[0], hit[2], minlength=len(keys)) * (2. ** -25)
    owner = f[2].cpu().numpy()
    scores = {name: np.full(len(keys), np.nan) for name in ARMS}
    index = d.copy()
    index.data = np.arange(d.nnz)
    records = {}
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
        response = torch.tanh(f[0] @ weight).cpu().numpy().astype(float)
        ref = stats(d, keys[~take, 1])
        before = prior[label]
        hard = np.asarray(before['models']['hard']['coef'])
        _, mat, _ = encode(x, ref, hard, p, response, 'hard')
        scores['hard'][take] = lex[take] + match(q, mat, sub)
        c = np.asarray(before['models']['both']['coef'])
        _, soft, _ = encode(d, ref, c, pos, response, 'both')
        m, grid = linear_map(d, pos, owner, ref, c, hit, keys)
        check(not np.isin(owner[m[~take].indices], ids).any(), 'Held token in training')
        actual = match(q, soft, keys)
        error = verify_rounding(soft, d, bound, grid + m @ response, actual)
        base = lex + actual
        scores['soft'][take] = base[take]
        train_terms = tasks(db, paired, ~take)
        held_terms = tasks(db, paired, take)
        left, right, _ = train_terms[0]
        scale = float(np.sqrt(np.mean((base[left] - base[right]) ** 2)))
        check(scale > 0., 'Scale')
        init = risk(base, held_terms, scale, False)[0]
        print(label, 'map', m.nnz, 'error', error, flush=True)
        heads, rec = fit_arms(f, response, m, ~take, base, train_terms, scale)
        motions = {}
        origin = soft[ids].data.astype(float)
        for name, v in heads.items():
            order = f[4].cpu().numpy() if name == 'shuffle' else None
            t = encode_response(f[0], response, v, order)
            _, mat, drift = encode(x, ref, c, p, t, 'both')
            pred = grid[take] + m[take] @ t
            val = match(q, mat, sub)
            err = verify_rounding(mat, x, bound[take], pred, val)
            scores[name][take] = lex[take] + val
            movement = np.abs(mat.data.astype(float) - origin)
            final = risk(scores[name], held_terms, scale, False)[0]
            motions[name] = dict(held=(final - init).tolist(), error=err, balance=drift,
                                 changed=int((movement > 0.).sum()), l1=float(movement.sum()))
        panel = evaluate(db, paired, scores, take)
        for task, info in panel.items():
            for name in ('lexical', 'hard', 'soft'):
                key = 'both' if name == 'soft' else name
                check(info['arms'][name] == before['tables'][task]['arms'][key], 'Ranks')
        records[label] = dict(scale=scale, peak=int(torch.cuda.max_memory_allocated()),
                              nnz=int(m.nnz), slots=int(x.nnz), error=error,
                              models=rec, motions=motions, tables=panel)
        print(label, panel['dual']['arms']['cone'], flush=True)
        del m, soft

    mask = np.isfinite(scores['soft'])
    check(small or mask.all(), 'Missing scores')
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    gates = {'all': screen(tables), 'outside': screen(outside)}
    passed = all(all(v.values()) for v in gates.values())
    out = dict(history=records, tables=tables, outside=outside, gate=gates, passed=passed)
    if not small:
        smoke = receipt('smoke')['scores']['history']['1']
        for name in ('models', 'motions', 'tables', 'scale', 'nnz', 'slots'):
            check(records['1'][name] == smoke[name], name)
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores)
        out['data'] = digest(path)
    return out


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.147 Cone residual',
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
