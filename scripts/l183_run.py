"""Replay fixed heads and audit transfer to conditional logits."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l115_run import inputs
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l155_run import teachers
from l156_run import PARENT as TEACHER
from l164_run import evaluate_all, panel
from l168_gate import encode, features, gate
from l168_run import states
from l171_refit import audit
from l175_ordinal import ordinal
from l180_slate import SEED, labels
from l182_spectral import SEED as BASIS_SEED
from l183_conditional import coverage, rectangles, table

ARMS = ('learned', 'permute', 'replay')

PARENT = '3b2f7e99ada9cfde85e72401a1b3b4b44a14428ea7f800afd31cb4f8e2707e04'
CONTROL = '01dc369e1e55859f95f57101471d2085eb3b13f52acd9be1f877100189b6ce07'


def config():
    files = ['l1-83-conditional.md', 'l183_conditional.py', 'l183_run.py', 'test_l183.py']
    check(digest(Path('../spectral-v182/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slate-v180/results/fit.json')) == CONTROL, 'Slate control')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, teacher=TEACHER,
                seed=SEED, basis=BASIS_SEED)


def run(small):
    idle()
    db = prepare()
    orig, paired, by = panel(db)
    with chdir('../slate-v180'):
        slate = receipt('smoke' if small else 'fit')['scores']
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
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'teacher')}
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
            if part == 'held':
                all_rows.append(rect)
        for arm in ARMS:
            if arm == 'replay':
                design = f
                coef = slate['history'][str(fold)]['learned']['coef']
            else:
                bank = ref['basis']['learned']
                x = f[0]
                center = x.new_tensor(bank['center'])
                v = x.new_tensor(bank['vectors'])
                if arm == 'permute':
                    v = v[np.random.default_rng(BASIS_SEED + int(fold)).permutation(len(v))]
                stats = ref[arm]['stats']
                extra = ((x @ v) - (center @ v)).square()
                extra.sub_(x.new_tensor(stats['location'])).div_(x.new_tensor(stats['scale']))
                design = (torch.cat([x, extra], dim=1), *f[1:])
                coef = ref[arm]['coef']
            weight = f[0].new_tensor(coef)
            out = encode(d, pos, gate(design, weight, 'learned'), True)
            del design
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['train'], hp['held'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        for arm in ARMS:
            check(report[k]['arms'][arm]['wins'] == prior[k]['arms'][arm]['wins'], 'Replay')
    if not small:
        check(report['dual']['arms']['teacher']['wins'] == 3269, 'Teacher')
    student = {k: scores[k] for k in (*ARMS, 'lexical')}
    panels = dict(all=np.concatenate(all_rows), dual=db['dual'][:, [0, 1, 3, 2]],
                  agree=paired['agree'][0])
    details = {}
    for name, rows in panels.items():
        rows = rows[np.isfinite(beta[rows[:, 0]])]
        check((db['block'][rows] == db['block'][rows[:, :1]]).all(), 'Fold')
        check((orig[rows[:, :2], 1] == orig[rows[:, 2:], 1]).all(), 'Common order')
        details[name] = table(rows, db['group'], student, scores['teacher'], beta)
    return dict(report, history=history, conditional=details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
