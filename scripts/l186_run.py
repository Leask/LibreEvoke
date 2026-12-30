"""Explicit conditional contrast with fixed spectral features."""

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
from l180_slate import SEED, labels
from l183_conditional import coverage, rectangles, table
from l186_event import ARMS, SEED as TURN_SEED, evaluate, fit, inputs as contrast

PARENT = '1ca4a80e998bcd730c4cf6507bff08621557f940ab36df10c7ffc3f2cd301710'
EXPOSURE = 'c75c18b67dec395e17cc320bac33de55867be1d1b3aa92071cae8b966dfc49d6'
CONTROL = '3b2f7e99ada9cfde85e72401a1b3b4b44a14428ea7f800afd31cb4f8e2707e04'


def config():
    check(digest(Path('../threshold-v185/results/fit.json')) == PARENT, 'Parent')
    files = ['l1-86-event.md', 'l186_event.py', 'l186_run.py', 'test_l186.py']
    check(digest(Path('../conditional-v183/results/fit.json')) == EXPOSURE, 'Exposure')
    check(digest(Path('../spectral-v182/results/fit.json')) == CONTROL, 'Basis control')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, teacher=TEACHER, exposure=EXPOSURE,
                seed=SEED, direction=TURN_SEED, steps=64)


def run(small):
    idle()
    db = prepare()
    orig, paired, by = panel(db)
    with chdir('../conditional-v183'):
        reference = receipt('smoke' if small else 'fit')['scores']
    with chdir('../spectral-v182'):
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
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'teacher', 'replay')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    all_rows = []
    beta = np.full(n, np.nan)
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        coef_mix = np.asarray(mixture[str(fold)]['learned']['coef'])
        mix = np.column_stack([base, dense, qwen]) @ coef_mix
        scores['teacher'][held] = mix[held]
        ref = prior['history'][str(fold)]
        beta[held] = ref['beta']
        hp = history[str(fold)] = {}
        for part, keep in (('train', ~held), ('held', held)):
            aux = labels(orig, grade, raw['family'], db['group'], ~keep,
                         mix, dense, qwen, SEED + int(fold))
            if part == 'train':
                check(aux[-1] == ref['support'], 'Training pool')
            rect = rectangles(orig, raw['family'], db['group'], keep, *aux[:2])
            dual = db['dual'][keep[db['dual'][:, 0]]]
            hp[part] = coverage(rect, dual, orig, db['group'])
            check(hp[part] == reference['history'][str(fold)][part], 'Rectangles')
            if part == 'held':
                all_rows.append(rect)
            else:
                train = aux
                extra, hp['events'] = contrast(rect, db['group'], held, mix, grade, TURN_SEED + int(fold))
        x = f[0]
        bank = ref['basis']['learned']
        v = x.new_tensor(bank['vectors'])
        stats = ref['learned']['stats']
        col = ((x @ v) - (x.new_tensor(bank['center']) @ v)).square()
        col.sub_(x.new_tensor(stats['location'])).div_(x.new_tensor(stats['scale']))
        design = (torch.cat([x, col], dim=1), *f[1:])
        hp['mass'] = {}
        for arm in (*ARMS, 'replay'):
            if arm == 'replay':
                weight = x.new_tensor(ref['learned']['coef'])
            else:
                weight, hp[arm] = fit(design, terms, base, held, train, extra, arm)
            out = encode(d, pos, gate(design, weight, 'learned'), True)
            hp['mass'][arm] = movement(d, out, keys[held, 1])
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        del design
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        check(report[k]['arms']['replay']['wins'] == prior[k]['arms']['learned']['wins'], 'Replay')
    student = {k: scores[k] for k in (*ARMS, 'lexical', 'replay')}
    panels = dict(all=np.concatenate(all_rows), dual=db['dual'][:, [0, 1, 3, 2]],
                  agree=paired['agree'][0])
    details = {}
    direct = {}
    for name, rows in panels.items():
        rows = rows[np.isfinite(beta[rows[:, 0]])]
        check((db['block'][rows] == db['block'][rows[:, :1]]).all(), 'Fold')
        check((orig[rows[:, :2], 1] == orig[rows[:, 2:], 1]).all(), 'Common order')
        details[name] = table(rows, db['group'], student, scores['teacher'], beta)
        if name == 'dual':
            for k, value in scores.items():
                m = value[rows[:, ::2]] - value[rows[:, 1::2]]
                direct[k] = int((m[:, 0] > m[:, 1]).sum())
    event = evaluate(panels['all'], grade, db['group'], scores)
    return dict(report, history=history, conditional=details, direct=direct, event=event,
                peak=torch.cuda.max_memory_allocated())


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.86 Human agreement event',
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
