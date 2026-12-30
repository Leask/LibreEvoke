"""How much teacher information passes through the shared peak gate?"""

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
from l115_run import inputs
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l155_run import teachers
from l156_run import PARENT as TEACHER
from l164_run import evaluate_all, panel
from l168_gate import contributions, encode, features, gate
from l168_run import states
from l171_refit import audit
from l175_ordinal import ordinal
from l180_slate import SEED, labels
from l181_capture import alignment, measure, temperature

ARMS = ('learned', 'human', 'shuffle', 'qwen', 'dense')

PARENT = '01dc369e1e55859f95f57101471d2085eb3b13f52acd9be1f877100189b6ce07'


def config():
    files = ['l1-81-capture.md', 'l181_capture.py', 'l181_run.py', 'test_l181.py']
    check(digest(Path('../slate-v180/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, teacher=TEACHER, seed=SEED)


def run(small):
    idle()
    db = prepare()
    orig, paired, by = panel(db)
    with chdir('../slate-v180'):
        prior = receipt('smoke' if small else 'fit')['scores']
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    grade = ordinal(orig, raw['rows'])
    qwen, dense = teachers(db)
    with chdir('../mixture-v155'):
        mixture = receipt('fit')['scores']['history']
    row, doc, term, role, _ = evidence(db)
    q, d, _, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    slots = np.arange(d.nnz, dtype=np.int32)
    terms = contributions(d, slots, keys, hits(q, d, keys))
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        coef = np.asarray(mixture[str(fold)]['learned']['coef'])
        mix = np.column_stack([base, dense, qwen]) @ coef
        ref = prior['history'][str(fold)]
        pred = dict(lexical=base)
        for arm in ARMS:
            weight = torch.tensor(ref[arm]['coef'], dtype=torch.float32, device='cuda')
            out = encode(d, pos, gate(f, weight, 'learned'), True)
            pred[arm] = lex + match(q, out, keys)
            scores[arm][held] = pred[arm][held]
            if arm == 'learned':
                t = torch.tanh(f[0] @ weight).cpu().numpy().astype(float)
        hp = history[str(fold)] = {}
        for part, keep in (('train', ~held), ('held', held)):
            aux = labels(orig, grade, raw['family'], db['group'], ~keep,
                         mix, dense, qwen, SEED + int(fold))
            if part == 'train':
                check(aux[-1] == ref['support'], 'Pair drift')
                beta = hp['beta'] = temperature(base, aux)
            kl, g = measure(pred, aux, beta)
            check(not g[~keep].any(), 'Split')
            grad = alignment(d, pos, owner, terms, g, t)
            counts = audit(db, paired, pred, keep)
            hp[part] = dict(kl=kl, gradient=grad, counts=counts, n=aux[-1]['pairs'])
            print(fold, part, kl['lexical'], kl['learned'], grad['keep'], grad['fraction'])
    report = evaluate_all(db, scores, small, paired)
    for k in ('dual', 'ordinary', 'agree'):
        for arm in ARMS:
            check(report[k]['arms'][arm]['wins'] == prior[k]['arms'][arm]['wins'], 'Replay')
    return dict(report, history=history)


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
