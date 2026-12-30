"""Measure strict transitions and symmetric effects of the conditional objective."""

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
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l155_run import teachers
from l156_run import PARENT as TEACHER
from l164_run import evaluate_all, panel
from l168_gate import encode, features, gate
from l168_run import states
from l171_refit import audit
from l184_opposite import ARMS
from l185_threshold import analyze

PARENT = 'd26ed0109ac58927ccde65753cb0402dc7f98c1f361fa62cc5da3a8382acc387'
CONTROL = '3b2f7e99ada9cfde85e72401a1b3b4b44a14428ea7f800afd31cb4f8e2707e04'


def config():
    files = ['l1-85-threshold.md', 'l185_threshold.py', 'l185_run.py', 'test_l185.py']
    check(digest(Path('../opposite-v184/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../spectral-v182/results/fit.json')) == CONTROL, 'Basis control')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, teacher=TEACHER)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../opposite-v184'):
        reference = receipt('smoke' if small else 'fit')['scores']
    with chdir('../spectral-v182'):
        prior = receipt('smoke' if small else 'fit')['scores']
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
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'teacher', 'replay')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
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
        hp = history[str(fold)] = {}
        x = f[0]
        bank = ref['basis']['learned']
        v = x.new_tensor(bank['vectors'])
        stats = ref['learned']['stats']
        col = ((x @ v) - (x.new_tensor(bank['center']) @ v)).square()
        col.sub_(x.new_tensor(stats['location'])).div_(x.new_tensor(stats['scale']))
        design = (torch.cat([x, col], dim=1), *f[1:])
        for arm in (*ARMS, 'replay'):
            if arm == 'replay':
                weight = x.new_tensor(ref['learned']['coef'])
            else:
                weight = x.new_tensor(reference['history'][str(fold)][arm]['coef'])
            out = encode(d, pos, gate(design, weight, 'learned'), True)
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        del design
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        for arm, stats in report[k]['arms'].items():
            check(stats['wins'] == reference[k]['arms'][arm]['wins'], 'Replay')
    ix = db['dual']
    ix = ix[np.isfinite(scores['lexical'][ix[:, 0]])]
    margins = {k: v[ix[:, ::2]] - v[ix[:, 1::2]] for k, v in scores.items()}
    for arm, m in margins.items():
        check(int((m.sum(1) > 0.).sum()) == reference['direct'][arm], 'Direction')
    results = {k: analyze(margins[k], margins['learned'], margins['teacher'],
                          db['group'][ix[:, 0]]) for k in ('lexical', 'replay', 'repeat')}
    return dict(report, history=history, threshold=results)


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
