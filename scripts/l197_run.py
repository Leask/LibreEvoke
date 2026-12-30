"""A shared readout for lexical term states and semantic peak states."""

import argparse
import os
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l154_run import LEX, data
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_gate import contributions, encode, features, gate
from l168_run import states
from l171_refit import audit
from l195_run import states as words
from l195_wordgate import encode as lexical_encode
from l195_wordgate import fold_input, setup
from l197_tiedgate import ARMS, SEED, movement, train

PARENT = '6498cbd162c9764c44b6c0177d11ae96ca239052868590907b2f82056d8a3fa3'
WORD = 'f0927bc829857e7887fe21a3135cf6305cec9f2e119b2ff5263c4555c5426000'
SEM = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-97-tiedgate.md', 'l197_tiedgate.py', 'l197_run.py', 'test_l197.py']
    check(digest(Path('../scaleaudit-v196/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../wordgate-v195/results/fit.json')) == WORD, 'Word')
    check(digest(Path('../gate-v168/results/fit.json')) == SEM, 'Semantic')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, word=WORD, semantic=SEM, seed=SEED, steps=64)


def read(folder, small):
    with chdir(folder):
        return receipt('smoke' if small else 'fit')['scores']


def run(small):
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'CUBLAS configuration')
    idle()
    db = prepare()
    _, paired, by = panel(db)
    ref_s = read('../gate-v168', small)
    ref_l = read('../wordgate-v195', small)
    q, d, _, keys = data(db)
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    terms = contributions(d, pos, keys, hits(q, d, keys))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    idle()
    sem = features(d, pos, owner, h, 'cuda')
    del h
    x, h, count, role, row, slot, term, word_owner = words(db)
    word_pos, valid_owner, design = setup(x, count, h, 'cuda')
    del h
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'semantic', 'word', 'stack')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    sem_owner = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        test = np.isin(np.unique(db['ids']), db['ids'][held])
        check(np.array_equal(test[keys[:, 1]], held), 'Product overlap')
        w = np.asarray(by[str(fold)]['learned']['weights'])
        values = (x.data.astype(float) * w[role].mean(1)).astype('f')
        lexical = fold_input(design, values, word_pos >= 0, valid_owner)
        sub = row, word_pos[slot], values[slot].astype(float) * term
        base = db['sem'] + np.bincount(row, sub[-1], minlength=n)
        scores['lexical'][held] = base[held]
        pair = [torch.tensor(ref['history'][str(fold)]['learned']['coef'], device='cuda')
                for ref in (ref_s, ref_l)]
        hp = history[str(fold)] = {}
        for arm in ('stack', *ARMS):
            if arm == 'stack':
                a, b = pair
                hp[arm] = {}
            else:
                (a, b), hp[arm] = train((sem, lexical), (terms, sub), base, db, held, arm)
            new_d = encode(d, pos, gate(sem, a, 'learned'), True)
            new_x, err = lexical_encode(values, word_pos, gate(lexical, b, 'learned'), word_owner, True)
            u = match(q, new_d, keys[held])
            v = np.bincount(row, term * new_x[slot], minlength=n)[held]
            scores[arm][held] = u + v
            hp[arm]['sem'] = movement(d.data, new_d.data, test[sem_owner])
            hp[arm]['word'] = movement(values, new_x, test[word_owner])
            hp[arm]['error'] = err
            if arm == 'stack':
                scores['word'][held] = db['sem'][held] + v
                scores['semantic'][held] = u + np.bincount(row, sub[-1], minlength=n)[held]
        hp['counts'] = audit(db, paired, scores, held)
        for name, r in hp['counts'].items():
            check(r['word'] == ref_l['history'][str(fold)]['counts'][name]['learned'], 'Word replay')
        print(fold, hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
    for name in ('dual', 'ordinary', 'agree'):
        for arm, ref in [('semantic', ref_s), ('word', ref_l)]:
            check(report[name]['arms'][arm]['wins'] == ref[name]['arms']['learned']['wins'], 'Single')
    return dict(report, history=history, peak=torch.cuda.max_memory_allocated())


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.97 Tied lexical and semantic heads',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
            for key, stats in report[name]['arms'].items():
                value = stats['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
