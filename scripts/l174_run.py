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
from l170_slack import adjust
from l171_refit import audit
from l174_factorial import contrast

PARENT = '46bb87e579fdd913b47c8f73c154d77801e0477a932778ca3b5cdb07f52bf204'
REPLAY = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-74-factorial.md', 'l174_factorial.py', 'l174_run.py', 'test_l174.py']
    check(digest(Path('../slack-v170/results/fit.json')) == REPLAY, 'Factor baseline')
    check(digest(Path('../ties-v173/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, context=DOC, replay=REPLAY, control=CONTROL)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../neighbors-v166b'):
        control = receipt('fit')['scores']['history']
    with chdir('../gate-v168'):
        old = receipt('fit')['scores']
    with chdir('../ties-v173'):
        student = receipt('fit')['scores']
    with chdir('../slack-v170'):
        cal = receipt('fit')['scores']
    q, d, loc, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    n = len(keys)
    arms = ('learned', 'shuffle', 'flat', 'replay', 'ties', 'document', 'collapsed', 'lexical')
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
        for k in ('learned', 'flat', 'shuffle', 'replay'):
            if k == 'replay':
                vec = old['history'][str(fold)]['learned']['coef']
            else:
                vec = student['history'][str(fold)][k]['coef']
            weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
            t = torch.tanh(f[0] @ weight).cpu().numpy()
            if k in ('replay', 'learned'):
                out = 'ties' if k == 'learned' else 'document'
                new = encode(d, pos, gate(f, weight, 'learned'), True)
                scores[out][held] = lex[held] + match(q, new, keys[held])
            new, hp[k] = adjust(d, band, c, pos, t)
            scores[k][held] = lex[held] + match(q, new, keys[held])
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'])
    result = evaluate_all(db, scores, small, paired)
    tables = {}
    for name in ('dual', 'ordinary', 'agree'):
        ix = paired[name][0] if name == 'agree' else db[name]
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        else:
            for key, src in [('document', old), ('ties', student), ('replay', cal)]:
                check(result[name]['arms'][key]['wins'] == src[name]['arms']['learned']['wins'], key)
            check(result[name]['arms']['collapsed']['wins'] == cal[name]['arms']['collapsed']['wins'],
                  'Baseline')
        tables[name] = contrast(scores, ix, db['group'][ix[:, 0]])
    return dict(result, history=history, tables=tables)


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
