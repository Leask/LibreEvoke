"""Inspect gradient alignment before considering a new optimizer."""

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
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_gate import contributions, encode, features, gate
from l168_run import states
from l176_geometry import derivatives, risks, summary, tasks

PARENT = '374ed2c5ada08c2309575ede6c472dd0874e5f6c127e93c8cb6fdccfd3888cf1'
CONTROL = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-76-geometry.md', 'l176_geometry.py', 'l176_run.py', 'test_l176.py']
    check(digest(Path('../ordinal-v175/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == CONTROL, 'Strict control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL)


def design(f, terms):
    h, _, owner, wt, _, n = f
    device = h.device
    row, ix, val = terms
    h = h.double()
    wt = wt.double()
    row, ix = [torch.as_tensor(x, dtype=torch.long, device=device) for x in (row, ix)]
    val = torch.as_tensor(val, dtype=torch.float64, device=device)

    def score(base, w):
        t = torch.tanh(h @ w)
        mean = t.new_zeros(n).index_add(0, owner, t * wt)
        delta = torch.cat([.25 * (t - mean[owner]), t.new_zeros(1)])
        return base.index_add(0, row, val * delta[ix])

    return score


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../gate-v168'):
        control = receipt('smoke' if small else 'fit')['scores']
    q, d, _, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
    terms = contributions(d, pos, keys, hits(q, d, keys))
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    score = design(f, terms)
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in ('lexical', 'learned')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        start = db['sem'] + lex
        scores['lexical'][held] = start[held]
        prior = control['history'][str(fold)]['learned']
        weight = torch.tensor(prior['coef'], device='cuda', dtype=torch.float32)
        out = encode(d, pos, gate(f, weight, 'learned'), True)
        scores['learned'][held] = lex[held] + match(q, out, keys[held])
        base = torch.as_tensor(start, device='cuda', dtype=torch.float64)
        train, test = [tasks(db, paired, take, 'cuda') for take in (~held, held)]

        def measure(x):
            values = score(base, x) / prior['scale']
            return torch.cat([risks(values, train), risks(values, test)])

        hp = history[str(fold)] = {}
        for key, v in [('zero', weight * 0.), ('fitted', weight)]:
            mat, loss, error = derivatives(measure, v.double())
            hp[key] = dict(summary(mat[:4], mat[4:]), losses=loss, error=error)
            print(fold, key, hp[key]['retained'], hp[key]['baseline'], hp[key]['protected'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        check(report[k]['arms']['learned']['wins'] == control[k]['arms']['learned']['wins'], 'Replay')
    return dict(report, history=history, peak=torch.cuda.max_memory_allocated())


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
