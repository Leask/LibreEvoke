"""Evaluate diagonal sensitivity features on unchanged query support."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_gate import encode, features, fit, gate
from l168_run import states
from l169_side import query_terms
from l171_refit import audit
from l172_diagonal import ARMS, SEED, SPEC, dictionary, inputs, normalize, permutation

PARENT = '94fc18f3905cec3fdf5ceb230bc317a745bd8826e59c19d0b33438592e311b60'
CONTROL = 'd472e50cde3d1daa7189aeacc251fd67ea93dd4d98cef213d963174a58b75b70'


def config():
    files = ['l1-72-diagonal.md', 'l172_diagonal.py', 'l172_run.py', 'test_l172.py']
    check(digest(Path('../refit-v171/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../side-v169/results/fit.json')) == CONTROL, 'Token baseline')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, model=SPEC['sha256'], seed=SEED, steps=64)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../side-v169'):
        prior = receipt('smoke' if small else 'fit')['scores']
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    pos, owner, h = states(q, ids, 'query')
    row, doc, term, role, _ = evidence(db)
    slot = np.arange(q.nnz)
    terms = query_terms(q, slot, keys, hits(q, d, keys))
    w, b = dictionary()
    maps = permutation(pos, len(w))
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(q, pos, owner, h, 'cuda')
    source = torch.as_tensor(h, device='cuda', dtype=torch.float32)
    weights, bias = w.cuda(), b.cuda()
    posting = np.repeat(np.arange(q.shape[0]), np.diff(q.indptr))
    check(np.array_equal(posting, owner[pos]), 'Owner drift')
    mass = q.data.astype(float) / np.bincount(posting, q.data)[posting]
    parts = (None, torch.as_tensor(posting, device='cuda'),
             torch.as_tensor(mass, dtype=torch.float32, device='cuda'), None, q.shape[0])
    basis = {a: normalize(inputs(source, bias, weights, q.indices, pos, maps, a)) for a in ARMS}
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'replay')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        coef = prior['history'][str(fold)]['learned']['coef']
        qw = torch.tensor(coef, dtype=torch.float32, device='cuda')
        alt = encode(q, pos, gate(f, qw, 'learned'), True)
        scores['replay'][held] = lex[held] + match(alt, d, keys[held])
        hp = history[str(fold)] = {}
        for arm in ARMS:
            design = (basis[arm], *parts)
            weight, hp[arm] = fit(design, terms, base, db, held, 'learned')
            out = encode(q, slot, gate(design, weight, 'learned'), True)
            scores[arm][held] = lex[held] + match(out, d, keys[held])
            hp[arm]['changed'] = int(np.sum(q.data != out.data))
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['learned']['loss'], hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        check(report[k]['arms']['replay']['wins'] == prior[k]['arms']['learned']['wins'], 'Query replay')
    return dict(report, history=history, peak=torch.cuda.max_memory_allocated(),
                permuted=int((maps[0] != slot).sum()), slots=q.nnz)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.72 Diagonal features',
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
