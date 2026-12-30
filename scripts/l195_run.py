"""Train independently encodable title-term residuals on FIT preferences."""

import argparse
import os
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l115_run import inputs
from l123_run import prepare
from l149_role import predict
from l153_run import identity
from l154_run import LEX
from l164_run import evaluate_all, panel
from l168_gate import fit, gate
from l171_refit import audit
from l195_wordgate import ARMS, SEED, cross_word, encode, fold_input, setup

PARENT = '117b72a7cda0e68349c6f3ebcb1dd00a7bd5f94cbcd2097f94ae9ce21b9097e9'
CONTROL = 'b4bdea46ce0d639e72229915618eeb8bcc0cf4963dd7626c55d1c6a71bbc9aa7'


def config():
    files = ['l1-95-wordgate.md', 'l195_wordgate.py', 'l195_run.py', 'test_l195.py']
    check(digest(Path('../wordstate-v194/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../gate-v168/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, seed=SEED, steps=64,
                workspace=':4096:8')


def states(db):
    with chdir('../exchange-v115'):
        d = inputs()[-1][np.unique(db['ids'])].tocsr()
    with chdir('../wordstate-v194'):
        src = receipt('fit')['features']['document']
        path = DATA / 'fit-document.npz'
        check(digest(path) == src['sha'] and identity(d) == src['source'], 'Inventory')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['ids'], np.unique(db['ids'])), 'IDs')
            h, count, role = z['h'], z['count'], z['role']
            row, slot, term = z['row'], z['pos'], z['term']
    owner = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    check(np.array_equal(owner[slot], np.searchsorted(np.unique(db['ids']), db['ids'][row])),
          'Owners')
    check(np.allclose(np.bincount(row, d.data[slot] * term, minlength=len(db['ids'])),
                      db['bm'], rtol=0., atol=1.e-10), 'BM25 drift')
    return d, h, count, role, row, slot, term, owner


def run(small):
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'CUBLAS configuration')
    idle()
    db = prepare()
    _, paired, by = panel(db)
    d, h, count, role, row, slot, term, owner = states(db)
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    pos, owners, design = setup(d, count, h, 'cuda')
    del h
    valid = pos >= 0
    n = len(db['block'])
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        test = np.isin(np.unique(db['ids']), db['ids'][held])
        check(not np.intersect1d(db['ids'][held], db['ids'][~held]).size, 'Document leak')
        w = np.asarray(by[str(fold)]['learned']['weights'])
        values = (d.data.astype(float) * w[role].mean(1)).astype('f')
        base = db['sem'] + predict(n, row, d.data[slot].astype(float), term, role[slot], w)
        terms = row, pos[slot], values[slot].astype(float) * term
        check(np.allclose(db['sem'] + np.bincount(row, terms[-1], minlength=n),
                          base, rtol=0., atol=1.e-12), 'Lexical replay')
        scores['lexical'][held] = base[held]
        perm = cross_word(d.indices[valid], test[owners])
        hp = history[str(fold)] = dict(swapped=int((perm != np.arange(len(perm))).sum()),
                                      eligible=int((~test[owners]).sum()))
        scope = test[owner]
        for arm in ARMS:
            mode = 'shuffle' if arm == 'sameword' else arm
            f = fold_input(design, values, valid, owners, perm if arm == 'sameword' else None)
            weight, info = fit(f, terms, base, db, held, mode)
            out, err = encode(values, pos, gate(f, weight, mode), owner, mode not in ('prior', 'full'))
            scores[arm][held] = (db['sem'] + np.bincount(row, term * out[slot], minlength=n))[held]
            movement = np.abs(out[scope].astype(float) - values[scope]).sum() / values[scope].sum(dtype=float)
            hp[arm] = dict(info, error=err, movement=float(movement))
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'])
    report = evaluate_all(db, scores, small, paired)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.95 Lexical context',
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
