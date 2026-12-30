"""Historical item-level leverage audit, never a selection pass."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l127_router import match
from l149_role import predict
from l160_common import roles
from l168_gate import encode, gate
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_masssplit import evaluate
from l1116_run import source
from l1117_leverage import ARMS, trace

PARENT = 'f78c916cfb50afe18bd257155dfa4cebd7c1d5a2701b3ec13fac6feb55df6338'
PRIOR = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-117-leverage.md', 'l1117_leverage.py', 'l1117_run.py', 'test_l1117.py']
    check(digest(Path('../masssplit-v1116/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slack-v170/results/fit.json')) == PRIOR, 'Prior')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL)


def run(small):
    idle()
    db, paired, by, control, old, q, d, loc, keys, pos, row, doc, term, role, f = source()
    with chdir('../slack-v170'):
        prior = receipt('fit')['scores']
    scores = {k: np.full(len(keys), np.nan) for k in ARMS}
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        label = str(fold)
        train = keys[~held, 1]
        check(not np.intersect1d(train, keys[held, 1]).size, 'Product leakage')
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        scores['lexical'][held] = (db['sem'] + lex)[held]
        band = roles(d, loc, train) // 4
        c = np.asarray(control[label]['collapsed']['coef'])
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        new = encode(d, pos, gate(f, weight, 'learned'), True)
        scores['document'][held] = lex[held] + match(q, new, keys[held])
        new.data[:] = (d.data * c[band]).astype('e')
        scores['grid'][held] = lex[held] + match(q, new, keys[held])
        del new
        new, _ = adjust(d, band, c, pos, response, True)
        scores['slack'][held] = lex[held] + match(q, new, keys[held])
        del new
        hp = dict(tables=evaluate(db, paired, scores, held),
                  trace=trace(db, paired, scores, held))
        history[label] = hp
        print(fold, hp['trace']['agree']['stats']['delta'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    other = evaluate(db, paired, scores, mask & (db['block'] != 0))
    if not small:
        for name, panel_data in tables.items():
            for k, key in [('slack', 'learned'), ('grid', 'collapsed'), ('lexical', 'lexical'),
                           ('document', 'document')]:
                ref = prior[name]['arms'][key]
                win, comp, _ = panel_data['arms'][k][0]
                check(win == ref['wins'] and abs(comp - ref['mean']) < 1.e-10, 'Historical rank')
    return dict(history=history, tables=tables, outside=other,
                trace=trace(db, paired, scores, mask),
                rest=trace(db, paired, scores, mask & (db['block'] != 0)))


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
