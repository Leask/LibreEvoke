"""Direct FIT preference training of bounded contextual semantic impacts."""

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
from l160_common import roles
from l164_run import evaluate_all, panel
from l168_gate import SEED, features
from l168_run import CONTROL, states
from l170_run import DOC
from l170_slack import adjust
from l171_refit import ARMS, audit, compile_scores, fit, training

PARENT = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-71-refit.md', 'l171_refit.py', 'l171_run.py', 'test_l171.py']
    check(digest(Path('../slack-v170/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, context=DOC, seed=SEED, steps=64)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../neighbors-v166b'):
        control = receipt('fit')['scores']['history']
    with chdir('../gate-v168'):
        prior = receipt('fit')['scores']['history']
    with chdir('../slack-v170'):
        ref = receipt('fit')['scores']
    q, d, loc, keys = data(db)
    pos, owner, states_in = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
    hit = hits(q, d, keys)
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    h, _, _, _, perm, _ = features(d, pos, owner, states_in, 'cuda')
    del states_in
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'collapsed', 'replay')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        scores['lexical'][held] = (db['sem'] + lex)[held]
        band = roles(d, loc, keys[~held, 1]) // 4
        c = np.asarray(control[str(fold)]['collapsed']['coef'])
        alt = d.copy()
        alt.data[:] = (d.data * c[band]).astype('e')
        scores['collapsed'][held] = lex[held] + match(q, alt, keys[held])
        base, delta = compile_scores(d, pos, keys, hit, band, c)
        train = training(db, held, paired, base + lex, delta, 'cuda')
        hp = history[str(fold)] = dict(nnz=delta.nnz)
        for arm in (*ARMS, 'replay'):
            if arm == 'replay':
                coef = torch.tensor(prior[str(fold)]['learned']['coef'], device='cuda')
                response = torch.tanh(h @ coef).cpu().numpy()
            else:
                response, hp[arm] = fit(h, perm, train, arm)
            out, _ = adjust(d, band, c, pos, response)
            actual = match(q, out, keys[held])
            ideal = base[held] + delta[held] @ response
            check(np.allclose(ideal, actual, rtol=.00051, atol=1.e-6), 'Projection drift')
            scores[arm][held] = lex[held] + actual
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['learned']['loss'], hp['counts']['dual'])
        del train, delta
    report = evaluate_all(db, scores, small, paired)
    if not small:
        for name in ('dual', 'ordinary', 'agree'):
            for arm, src in [('collapsed', 'collapsed'), ('replay', 'learned')]:
                check(report[name]['arms'][arm]['wins'] == ref[name]['arms'][src]['wins'], 'Replay drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.71 Constrained refit',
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
