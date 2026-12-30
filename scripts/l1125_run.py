"""Radius after blending."""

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
from l154_run import LEX
from l156_response import stats
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import encode, screen
from l1125_radius import ARMS, replay

PARENT = '2d97bae16a40d5f1861132e7a5f47eda827eb33b788f34a4d3cc46c2eefa23a1'
PRIOR = '2f7db3a7332f418fc628081e61662822c29c5fb6eab783eb228c0a7b4b12d1d6'


def config():
    files = ['l1-125-radius.md', 'l1125_radius.py', 'l1125_run.py', 'test_l1125.py']
    check(digest(Path('../softcells-v1124/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../crossfit-v1120/results/fit.json')) == PRIOR, 'Reference')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Grid')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                lexical=LEX, arms=list(ARMS))


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, control, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    with chdir('../softcells-v1124'):
        prior = receipt('fit')['scores']
    scores = {name: np.full(len(keys), np.nan) for name in ARMS}
    history = {}
    index = d.copy()
    index.data = np.arange(d.nnz)
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        p = pos[index[ids].data]
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        scores['lexical'][take] = (db['sem'] + lex)[take]
        vec = old['history'][label]['learned']['coef']
        weight = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        ref = stats(d, keys[~take, 1])
        h = np.asarray(control[label]['collapsed']['coef'])
        c = np.asarray(prior['history'][label]['models']['both']['coef'])
        permuted = response[f[4].cpu().numpy()]
        variants, hp = replay(x, ref, c, p, response, permuted)
        _, endpoint, err = encode(x, ref, c, p, response, 'both')
        check(err < 1.e-10, 'Soft conservation')
        check(np.array_equal(endpoint.data, variants['soft'].data), 'Soft endpoint')
        variants['hard_grid'], variants['hard'], _ = encode(x, ref, h, p, response, 'hard')
        _, variants['basis'], _ = encode(x, ref, h, p, response, 'both')
        _, variants['refit'], _ = encode(x, ref, c, p, response, 'hard')
        for key, mat in variants.items():
            scores[key][take] = lex[take] + match(q, mat, sub)
        tables = evaluate(db, paired, scores, take)
        for task, panel in tables.items():
            before = prior['history'][label]['tables'][task]['arms']
            for key in ['lexical', 'hard_grid', 'hard', 'soft']:
                expected = before['both' if key == 'soft' else key]
                check(panel['arms'][key] == expected, 'Reproduction')
        history[label] = dict(budget=hp, tables=tables)
        print(label, tables['dual']['arms']['combined'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    controls = ('lexical', 'hard_grid', 'hard', 'soft', 'shuffle')
    gates = {key: screen(tables, outside, key, controls) for key in ('combined', 'capped')}
    return dict(history=history, tables=tables, outside=outside, screen=gates)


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
