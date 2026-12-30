"""Audit training decisions without evaluating new held predictions."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l149_role import predict
from l156_response import hits
from l160_common import design, roles
from l168_gate import encode, gate
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_run import source
from l1118_switches import WORDS, compile_cells, panels
from l1119_fragility import audit, by_link

PARENT = 'aea6682f5f046e182dcd6df1752f22d50cd411e9d92960d3a66e5ddeebe89eb2'
PRIOR = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-119-fragility.md', 'l1119_fragility.py', 'l1119_run.py', 'test_l1119.py']
    check(digest(Path('../switches-v1118/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slack-v170/results/fit.json')) == PRIOR, 'Prior')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                policies=len(WORDS))


def run(small):
    idle()
    db, paired, by, control, old, q, d, loc, keys, pos, row, doc, term, role, f = source()
    with chdir('../switches-v1118'):
        prior = receipt('fit')['scores']['history']
    history = {}
    hit = hits(q, d, keys)
    _, slots = design(hit, d, keys, np.zeros_like(d.indices))
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        label = str(fold)
        train = keys[~held, 1]
        check(not np.intersect1d(train, keys[held, 1]).size, 'Product leakage')
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        band = roles(d, loc, train) // 4
        c = np.asarray(control[label]['collapsed']['coef'])
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        document = encode(d, pos, gate(f, weight, 'learned'), True)
        slack, _ = adjust(d, band, c, pos, response, True)
        inputs = panels(db, paired, held)
        base, delta = compile_cells(hit, slots, band, document.data,
                                    slack.data, len(keys), held)
        del document, slack
        stats, mass = by_link(db, inputs, base, delta, lex, db['sem'])
        old_choice = prior[label]['decisions']['guard']
        hp = audit(stats, mass, old_choice)
        history[label] = hp
        print(fold, hp['stats']['positive'], hp['n'], hp['changes'], hp['robust'], flush=True)
    return dict(history=history)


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
