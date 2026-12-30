"""Train just the fraction of the expected context-split channel."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits
from l164_run import evaluate_all, panel
from l168_run import states
from l171_refit import audit
from l187_kernel import ARMS, SEED, fit, signals

PARENT = '569b3becd8d666e29f616f268f316f638bea1955949809ef58be06b0b0448d57'
CONTROL = '14193e1276228d0330cfa90cc9058edbc93e9be388a9722edbc396afaed5354a'


def config():
    files = ['l1-87-kernel.md', 'l187_kernel.py', 'l187_run.py', 'test_l187.py']
    check(digest(Path('../event-v186/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../basis-v167/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, seed=SEED)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    query = states(q, ids, 'query')
    doc = states(d, np.unique(db['ids']), 'document')
    row, item, term, role, _ = evidence(db)
    hit = hits(q, d, keys)
    sem = np.bincount(hit[0], hit[2].astype(float) * hit[3], minlength=len(keys))
    check(np.allclose(sem, db['sem'], atol=1.e-6, rtol=1.e-6), 'Baseline semantic')
    idle()
    torch.use_deterministic_algorithms(True)
    corrections, meta = signals(q, d, query, doc, keys, hit, 'cuda')
    del query, doc
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        base = db['sem'] + predict(n, row, item, term, role, w)
        scores['lexical'][held] = base[held]
        hp = history[str(fold)] = {}
        for arm in ARMS:
            value, hp[arm] = fit(base, db['sem'], corrections.get(arm), db, held)
            scores[arm][held] = value[held]
        hp['counts'] = audit(db, paired, scores, held)
        print(fold, hp['counts']['dual'])
    return dict(evaluate_all(db, scores, small, paired), history=history,
                meta=meta, peak=torch.cuda.max_memory_allocated())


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.87 Context expectation',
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
