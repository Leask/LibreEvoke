"""Apply bank-trained mixtures to the untouched ordering of historical FIT."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import DATA, OUT, receipt
from l127_router import match
from l127_run import PARENT as WITNESS, witness
from l149_role import predict
from l154_run import LEX
from l156_response import stats
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l1116_masssplit import evaluate
from l1116_run import source
from l1120_crossfit import check_split
from l1124_softcells import encode
from l1138_run import PRIOR
from l1144_fixedmix import ARMS, SEED, changes, combine, permute, screen

INPUTS = {
    'witnessgap-v1143': '97c66ae12cdfc84f2799245a76acd74be7dbdc8004020a17ff4c3c28c41adcd7',
    'softcells-v1124': PRIOR,
    'gate-v168': DOC,
    'neighbors-v166b': CONTROL,
    'calibrated-v150': LEX,
    'witness-v126': WITNESS,
}


def config():
    files = ['l1-144-fixedmix.md', 'l1144_fixedmix.py', 'l1144_run.py', 'test_l1144.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, seed=SEED)


def history(name):
    path = Path('..') / name / 'results/fit.json'
    return json.loads(path.read_text())['scores']['history']


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, old, q, d, _, keys, pos, row, doc, term, role, f = source()
    prior = history('softcells-v1124')
    weights = history('witnessgap-v1143')
    original = np.column_stack([keys[:, 0], db['ids']])
    check(np.array_equal(np.unique(db['ids'])[keys[:, 1]], db['ids']), 'Key mismatch')
    title = witness(db, original)
    noise = permute(keys[:, 0], title)
    scores = {name: np.full(len(keys), np.nan) for name in ARMS}
    index = d.copy()
    index.data = np.arange(d.nnz)
    records = {}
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
        before = prior[label]
        for mode, name in [('hard', 'hard'), ('both', 'soft')]:
            c = np.asarray(before['models'][mode]['coef'])
            _, mat, _ = encode(x, ref, c, p, response, mode)
            scores[name][take] = lex[take] + match(q, mat, sub)
        scores['teacher'][take] = title[take]
        new = combine(scores['soft'][take], title[take], noise[take], weights[label])
        for key, value in new.items():
            scores[key][take] = value
        panel = evaluate(db, paired, scores, take)
        for task, info in panel.items():
            for name in ('lexical', 'hard', 'soft'):
                key = 'both' if name == 'soft' else name
                check(info['arms'][name] == before['tables'][task]['arms'][key], 'Ranks')
        records[label] = panel
        print(label, panel['dual']['arms']['a'], flush=True)

    mask = np.isfinite(scores['soft'])
    check(small or mask.all(), 'Missing scores')
    overall = {}
    gate = {}
    for scope, ix in [('all', mask), ('outside', mask & (db['block'] != 0))]:
        panel = evaluate(db, paired, scores, ix)
        for name, rows in [('dual', db['dual']), ('ordinary', db['ordinary']),
                           ('agree', paired['agree'][0])]:
            panel[name]['change'] = changes(rows[ix[rows[:, 0]]], scores)
        overall[scope] = panel
        gate[scope] = {k: screen(panel, k) for k in 'ab'}
    passed = all(all(v.values()) for col in gate.values() for v in col.values())
    results = dict(history=records, overall=overall, gate=gate, passed=passed)
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Smoke replay')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores)
        results['data'] = digest(path)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    if mode == 'fit':
        check(scores['history']['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, scores['passed'])


if __name__ == '__main__':
    main()
