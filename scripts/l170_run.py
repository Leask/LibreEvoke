"""Replay document context within spare posting ranges, no refit."""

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
from l154_run import data
from l160_common import roles
from l164_run import evaluate_all, panel
from l168_gate import encode, features, gate
from l168_run import CONTROL, states
from l169_run import PARENT as DOC
from l170_slack import adjust, wind

PARENT = 'd472e50cde3d1daa7189aeacc251fd67ea93dd4d98cef213d963174a58b75b70'


def config():
    files = ['l1-70-slack.md', 'l170_slack.py', 'l170_run.py', 'test_l170.py']
    check(digest(Path('../side-v169/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, context=DOC, control=CONTROL)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../neighbors-v166b'):
        control = receipt('fit')['scores']['history']
    with chdir('../gate-v168'):
        old = receipt('fit')['scores']
    q, d, loc, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    n = len(keys)
    arms = ('learned', 'shuffle', 'negated', 'across', 'document', 'collapsed', 'lexical')
    scores = {k: np.full(n, np.nan) for k in arms}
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
        hp = history[str(fold)] = {}
        for name in ('learned', 'shuffle'):
            vec = old['history'][str(fold)][name]['coef']
            weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
            t = torch.tanh(f[0] @ weight)
            if name == 'shuffle':
                t = t[f[4]]
            else:
                new = encode(d, pos, gate(f, weight, 'learned'), True)
                scores['document'][held] = lex[held] + match(q, new, keys[held])
            response = t.cpu().numpy()
            for k in ([name] if name == 'shuffle' else [name, 'negated', 'across']):
                y = -response if k == 'negated' else response
                new, hp[k] = adjust(d, band, c, pos, y, k != 'across')
                scores[k][held] = lex[held] + match(q, new, keys[held])
        print(fold, hp['learned'])
    result = evaluate_all(db, scores, small, paired)
    movements = {}
    for name in ('dual', 'ordinary', 'agree'):
        ix = paired[name][0] if name == 'agree' else db[name]
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        else:
            for k, key in [('document', 'learned'), ('collapsed', 'collapsed')]:
                check(result[name]['arms'][k]['wins'] == old[name]['arms'][key]['wins'], 'Replay')
        movements[name] = wind(scores['learned'], scores['collapsed'], ix)
    return dict(result, history=history, movements=movements)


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
