"""Test local versus global gradients on held historical preferences."""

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
from l168_gate import contributions, encode, features, gate
from l168_run import states
from l171_refit import audit
from l176_geometry import tasks
from l179_locality import ARMS, movement, solve

PARENT = '8f6bd3fe8fb266306bf6bb6a2f1f1e0c826fb5090725adc4e9bc0a9be298f3e1'
FIRST = '712f813e9a07186790b7b97c8a141478c6103f73a933da58f0ac0da62c1c5fbc'
CONTROL = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-79-locality.md', 'l179_locality.py', 'l179_run.py', 'test_l179.py']
    check(digest(Path('../crossing-v178/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == CONTROL, 'Strict control')
    check(digest(Path('../firststep-v177/results/fit.json')) == FIRST, 'First step')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, first=FIRST, lexical=LEX, control=CONTROL, steps=1)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../gate-v168'):
        control = receipt('smoke' if small else 'fit')['scores']
    with chdir('../firststep-v177'):
        one = receipt('smoke' if small else 'fit')['scores']
    q, d, _, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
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
        prior = control['history'][str(fold)]['learned']
        final = torch.tensor(prior['coef'], device='cuda', dtype=torch.float32)
        train = tasks(db, paired, ~held, 'cuda')
        hp = history[str(fold)] = solve(
            f, terms, base, train['ordinary'], prior['scale'],
            one['history'][str(fold)]['learned'])
        hp['mass'] = {}
        for arm in (*ARMS, 'replay'):
            weight = final if arm == 'replay' else torch.tensor(hp[arm]['coef'], device='cuda')
            mode = 'shuffle' if arm == 'shuffle' else 'learned'
            out = encode(d, pos, gate(f, weight, mode), True)
            hp['mass'][arm] = movement(d, out, keys[held, 1])
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['step'], hp['tau'], hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        check(report[k]['arms']['replay']['wins'] == control[k]['arms']['learned']['wins'], 'Replay')
        check(report[k]['arms']['plain']['wins'] == one[k]['arms']['learned']['wins'], 'Plain')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.79 Boundary locality',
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
