"""Distill complete orders without a direct hard preference loss."""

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
from l115_run import inputs
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l155_run import teachers
from l156_run import PARENT as TEACHER
from l164_run import evaluate_all, panel
from l168_gate import contributions, encode, features, gate
from l168_run import states
from l171_refit import audit
from l175_ordinal import ordinal
from l179_locality import movement
from l180_slate import ARMS, SEED, fit, labels

PARENT = 'f449c0098390abc01ad46e71ba0108b701604540e616eafcaedbba16ae167c1a'
CONTROL = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-80-slate.md', 'l180_slate.py', 'l180_run.py', 'test_l180.py']
    check(digest(Path('../locality-v179/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == CONTROL, 'Strict control')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, teacher=TEACHER, seed=SEED, steps=64)


def run(small):
    idle()
    db = prepare()
    orig, paired, by = panel(db)
    with chdir('../gate-v168'):
        prior = receipt('smoke' if small else 'fit')['scores']
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    grade = ordinal(orig, raw['rows'])
    qwen, dense = teachers(db)
    with chdir('../mixture-v155'):
        mixture = receipt('fit')['scores']['history']
    row, doc, term, role, _ = evidence(db)
    q, d, _, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    terms = contributions(d, pos, keys, hits(q, d, keys))
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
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
        coef = np.asarray(mixture[str(fold)]['learned']['coef'])
        mix = np.full(n, np.nan)
        mix[~held] = np.column_stack([base[~held], dense[~held], qwen[~held]]) @ coef
        aux = labels(orig, grade, raw['family'], db['group'], held,
                     mix, dense, qwen, SEED + int(fold))
        hp = history[str(fold)] = dict(support=aux[-1], mass={})
        for arm in (*ARMS, 'replay'):
            if arm == 'replay':
                coef = prior['history'][str(fold)]['learned']['coef']
                weight = torch.tensor(coef, dtype=torch.float32, device='cuda')
            else:
                weight, hp[arm] = fit(f, terms, base, held, aux, arm)
            out = encode(d, pos, gate(f, weight, 'learned'), True)
            hp['mass'][arm] = movement(d, out, keys[held, 1])
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['support'], hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        check(report[k]['arms']['replay']['wins'] == prior[k]['arms']['learned']['wins'], 'Replay')
    return dict(report, history=history, peak=torch.cuda.max_memory_allocated())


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.80 Complete orders',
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
