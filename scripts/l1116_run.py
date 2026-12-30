"""Document-level counterfactuals for the frozen L1.70 weights."""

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
from l164_run import panel
from l168_gate import features
from l168_run import CONTROL, states
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_masssplit import ARMS, evaluate, rebuild, screen

PARENT = '1d556672d47efb44e1d3d7f702fe2a8d99db6652a8d918f22782c2a157affa6b'
PRIOR = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-116-masssplit.md', 'l1116_masssplit.py', 'l1116_run.py', 'test_l1116.py']
    check(digest(Path('../triggernull-v1115/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slack-v170/results/fit.json')) == PRIOR, 'Prior')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL)


def source():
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
    return db, paired, by, control, old, q, d, loc, keys, pos, row, doc, term, role, f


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
        outputs, hp = rebuild(d, band, c, pos, response, train)
        reference, _ = adjust(d, band, c, pos, response, True)
        check(np.array_equal(outputs['slack'], reference.data), 'L1.70 bits')
        check(np.array_equal(outputs['grid'], (d.data * c[band]).astype('e')), 'Grid bits')
        for k, values in outputs.items():
            reference.data = values
            scores[k][held] = lex[held] + match(q, reference, keys[held])
        del outputs, reference
        hp['tables'] = evaluate(db, paired, scores, held)
        history[label] = hp
        print(fold, hp['scale'], hp['tables']['dual']['arms']['slack_unit'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    other = evaluate(db, paired, scores, mask & (db['block'] != 0))
    if not small:
        for name, panel_data in tables.items():
            for k, key in [('slack', 'learned'), ('grid', 'collapsed'), ('lexical', 'lexical')]:
                ref = prior[name]['arms'][key]
                win, comp, _ = panel_data['arms'][k][0]
                check(win == ref['wins'] and abs(comp - ref['mean']) < 1.e-10, 'Historical rank')
    return dict(history=history, tables=tables, outside=other, screen=screen(tables, other))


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
