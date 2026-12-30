"""Does the distance between ordered grades change strict decisions."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import prepare
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_gate import comparisons, contributions, encode, features, gate
from l168_run import states
from l171_refit import audit
from l175_ordinal import ARMS, SEED, bins, fit, ordinal, scales

PARENT = 'bcf5d9bace83c72263cf4d111a151bb43386e8ee755923942d36d7b44972f20c'
CONTROL = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-75-ordinal.md', 'l175_ordinal.py', 'l175_run.py', 'test_l175.py']
    check(digest(Path('../factorial-v174/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == CONTROL, 'Strict control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, seed=SEED, steps=64)


def run(small):
    idle()
    db = prepare()
    orig, paired, by = panel(db)
    with chdir('../gate-v168'):
        prior = receipt('smoke' if small else 'fit')['scores']
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    level = ordinal(orig, raw['rows'])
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
        i, j, mass = comparisons(db, held, False)
        factors = scales(level, orig, i, j, mass, SEED + int(fold))
        hp = history[str(fold)] = dict(pairs=len(i))
        for arm in (*ARMS, 'replay'):
            if arm == 'replay':
                coef = prior['history'][str(fold)]['learned']['coef']
                weight = torch.tensor(coef, dtype=torch.float32, device='cuda')
            else:
                weight, hp[arm] = fit(f, terms, base, db, held, factors, arm)
            out = encode(d, pos, gate(f, weight, 'learned'), True)
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['pairs'], hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        check(report[k]['arms']['replay']['wins'] == prior[k]['arms']['learned']['wins'], 'Replay')
    mask = db['block'] == 1 if small else np.ones(n, dtype=bool)
    return dict(report, history=history, peak=torch.cuda.max_memory_allocated(),
                grades=bins(db, scores, level, mask))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.75 Ordinal likelihood',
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
