"""Compare raw, linear and quadratic contextual token heads."""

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
from l180_slate import SEED, fit, labels
from l181_capture import measure, temperature
from l182_spectral import ARMS, RANK, SEED as BASIS_SEED, expand, modes, response

PARENT = 'e13c5e77ad2509f6fa520489cfa06ad80fa47dd739206283ffe7f25a6dc0fc59'
CONTROL = '01dc369e1e55859f95f57101471d2085eb3b13f52acd9be1f877100189b6ce07'


def config():
    files = ['l1-82-spectral.md', 'l182_spectral.py', 'l182_run.py', 'test_l182.py']
    check(digest(Path('../capture-v181/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slate-v180/results/fit.json')) == CONTROL, 'Slate control')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, teacher=TEACHER,
                seed=SEED, basis=BASIS_SEED, rank=RANK, steps=64)


def run(small):
    idle()
    db = prepare()
    orig, paired, by = panel(db)
    with chdir('../slate-v180'):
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
        coef_mix = np.asarray(mixture[str(fold)]['learned']['coef'])
        mix = np.full(n, np.nan)
        mix[~held] = np.column_stack([base[~held], dense[~held], qwen[~held]]) @ coef_mix
        aux = labels(orig, grade, raw['family'], db['group'], held,
                     mix, dense, qwen, SEED + int(fold))
        ref = prior['history'][str(fold)]
        check(aux[-1] == ref['support'], 'Training drift')
        beta = temperature(base, aux)
        hp = history[str(fold)] = dict(support=aux[-1], mass={}, basis={}, beta=beta)
        pred = dict(lexical=base)
        banks = {}
        for target in ('learned', 'human', 'shuffle'):
            e = response(f, terms, base, held, aux, target)
            loc, v, wt, eig = banks[target] = modes(f[0], e)
            hp['basis'][target] = dict(center=loc.tolist(), vectors=v.tolist(), eig=eig.tolist())
        for arm in (*ARMS, 'replay'):
            if arm == 'replay':
                design = f
                coef = ref['learned']['coef']
                weight = torch.tensor(coef, dtype=torch.float32, device='cuda')
            else:
                target = arm if arm in ('human', 'shuffle') else 'learned'
                center, v, wt, _ = banks[target]
                x, stats = expand(f[0], center, v, wt, arm, BASIS_SEED + int(fold))
                design = (x, *f[1:])
                weight, hp[arm] = fit(design, terms, base, held, aux, target)
                hp[arm]['stats'] = stats
                del x
            out = encode(d, pos, gate(design, weight, 'learned'), True)
            del design
            hp['mass'][arm] = movement(d, out, keys[held, 1])
            pred[arm] = lex + match(q, out, keys)
            scores[arm][held] = pred[arm][held]
        hp['counts'] = audit(db, paired, scores, held)
        hp['train'] = measure(pred, aux, beta)[0]
        mix[held] = np.column_stack([base[held], dense[held], qwen[held]]) @ coef_mix
        test = labels(orig, grade, raw['family'], db['group'], ~held,
                      mix, dense, qwen, SEED + int(fold))
        hp['held'] = measure(pred, test, beta)[0]
        print(fold, hp['held'], hp['counts']['dual'])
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.82 Signed token basis',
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
