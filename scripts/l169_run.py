"""Matched query-side and composed one-pass contextual scoring."""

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
from l153_run import identity
from l154_run import LEX, data
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_gate import ARMS, SEED, encode, features, fit, gate
from l168_run import states
from l169_side import changes, query_terms

PARENT = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'
CONTROL = '14193e1276228d0330cfa90cc9058edbc93e9be388a9722edbc396afaed5354a'


def config():
    files = ['l1-69-side.md', 'l169_side.py', 'l169_run.py', 'test_l169.py']
    check(digest(Path('../gate-v168/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../basis-v167/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, seed=SEED, steps=64)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../gate-v168'):
        old = receipt('smoke' if small else 'fit')['scores']
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    dp, do, dh = states(d, np.unique(db['ids']), 'document')
    pos, owner, h = states(q, ids, 'query')
    row, doc, term, role, _ = evidence(db)
    terms = query_terms(q, pos, keys, hits(q, d, keys))
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = features(d, dp, do, dh, 'cuda')
    f = features(q, pos, owner, h, 'cuda')
    del dh, h
    zero = gate(f, torch.zeros(768, device='cuda'), 'learned')
    check(identity(encode(q, pos, zero, True)) == identity(q), 'Zero intervention')
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'document', 'both')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        coef = old['history'][str(fold)]['learned']['coef']
        dw = torch.tensor(coef, dtype=torch.float32, device='cuda')
        alt = encode(d, dp, gate(frozen, dw, 'learned'), True)
        scores['document'][held] = lex[held] + match(q, alt, keys[held])
        hp = history[str(fold)] = {}
        for arm in ARMS:
            weight, hp[arm] = fit(f, terms, base, db, held, arm)
            shift = gate(f, weight, arm)
            out = encode(q, pos, shift, arm not in ('prior', 'full'))
            scores[arm][held] = lex[held] + match(out, d, keys[held])
            if arm == 'learned':
                scores['both'][held] = lex[held] + match(out, alt, keys[held])
            hp[arm]['changed'] = int(np.sum(q.data != out.data))
        print(fold, hp['learned']['loss'])
    report = evaluate_all(db, scores, small, paired)
    tables = {}
    for key in ('dual', 'ordinary', 'agree'):
        ix = paired[key][0] if key == 'agree' else db[key]
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        check(report[key]['arms']['document']['wins'] == old[key]['arms']['learned']['wins'],
              'Document replay')
        tables[key] = changes(*(scores[k] for k in ('lexical', 'learned', 'document', 'both')), ix)
    return dict(report, history=history, peak=torch.cuda.max_memory_allocated(), tables=tables)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.69 Query gate',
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
