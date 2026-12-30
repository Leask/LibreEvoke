"""Measure actual held score movements by strict outcome."""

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
from l164_run import evaluate_all, panel
from l168_gate import encode, features, gate
from l168_run import states
from l178_crossing import partition

PARENT = '712f813e9a07186790b7b97c8a141478c6103f73a933da58f0ac0da62c1c5fbc'
CONTROL = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-78-crossing.md', 'l178_crossing.py', 'l178_run.py', 'test_l178.py']
    check(digest(Path('../firststep-v177/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == CONTROL, 'Strict control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../gate-v168'):
        control = receipt('smoke' if small else 'fit')['scores']
    with chdir('../firststep-v177'):
        step = receipt('smoke' if small else 'fit')['scores']
    q, d, _, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in ('learned', 'shuffle', 'lexical', 'replay')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    scale = np.full(n, np.nan)
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        prior = control['history'][str(fold)]['learned']
        scale[held] = prior['scale']
        for arm in ('learned', 'shuffle', 'replay'):
            a = prior if arm == 'replay' else step['history'][str(fold)][arm]
            weight = torch.tensor(a['coef'], device='cuda', dtype=torch.float32)
            mode = 'shuffle' if arm == 'shuffle' else 'learned'
            out = encode(d, pos, gate(f, weight, mode), True)
            scores[arm][held] = lex[held] + match(q, out, keys[held])
        history[str(fold)] = partition(db, paired, scores, scale, held)
        print(fold, history[str(fold)]['dual']['learned']['component'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        for arm in ('learned', 'shuffle', 'replay'):
            check(report[k]['arms'][arm]['wins'] == step[k]['arms'][arm]['wins'], 'Replay')
    table = partition(db, paired, scores, scale, np.isfinite(scale))
    return dict(report, history=history, table=table)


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
