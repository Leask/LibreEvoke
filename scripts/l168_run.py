"""Direct FIT preference training of bounded contextual semantic impacts."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l123_run import prepare
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l153_run import identity
from l154_run import LEX, data
from l156_response import hits
from l160_common import roles
from l164_run import evaluate_all, panel
from l167_basis import validate
from l168_gate import ARMS, SEED, contributions, encode, features, fit, gate

PARENT = '14193e1276228d0330cfa90cc9058edbc93e9be388a9722edbc396afaed5354a'
CONTROL = '36336167d809c70bf6a80e2f5cc681dd2c494906744515e5b1ba616c1cb40b77'


def config():
    files = ['l1-68-gate.md', 'l168_gate.py', 'l168_run.py', 'test_l168.py']
    check(digest(Path('../basis-v167/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, control=CONTROL, seed=SEED, steps=64)


def states(x, ids, side):
    with chdir('../basis-v167'):
        info = receipt('fit')['features'][side]
        path = DATA / ('fit-' + side + '.npz')
        check(digest(path) == info['sha'] and identity(x) == info['source'], 'State drift')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(ids, z['ids']), 'Peak identity')
            pos, owner, h = z['pos'], z['owner'], z['h']
    got = validate(x, pos, owner, h)
    check(all(info[k] == v for k, v in got.items()), 'Peak alignment')
    return pos, owner, h


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../neighbors-v166b'):
        control = receipt('fit')['scores']['history']
    q, d, loc, keys = data(db)
    check((np.diff(d.indptr) > 0).all(), 'Empty document')
    pos, owner, h = states(d, np.unique(db['ids']), 'document')
    row, doc, term, role, _ = evidence(db)
    terms = contributions(d, pos, keys, hits(q, d, keys))
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    f = features(d, pos, owner, h, 'cuda')
    del h
    zero = gate(f, torch.zeros(768, device='cuda'), 'learned')
    check(identity(encode(d, pos, zero, True)) == identity(d), 'Zero intervention')
    n = len(keys)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'collapsed')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        w = np.asarray(by[str(fold)]['learned']['weights'])
        lex = predict(n, row, doc, term, role, w)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        band = roles(d, loc, keys[~held, 1]) // 4
        c = np.asarray(control[str(fold)]['collapsed']['coef'])
        alt = d.copy()
        alt.data[:] = (d.data * c[band]).astype('e')
        scores['collapsed'][held] = lex[held] + match(q, alt, keys[held])
        hp = history[str(fold)] = {}
        for arm in ARMS:
            weight, hp[arm] = fit(f, terms, base, db, held, arm)
            shift = gate(f, weight, arm)
            out = encode(d, pos, shift, arm not in ('prior', 'full'))
            scores[arm][held] = lex[held] + match(q, out, keys[held])
            hp[arm]['changed'] = int(np.sum(d.data != out.data))
        print(fold, hp['learned']['loss'])
    report = evaluate_all(db, scores, small, paired)
    if not small:
        for name, count in [('dual', 3111), ('ordinary', 323282)]:
            check(report[name]['arms']['collapsed']['wins'] == count, 'Control drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.68 Context gate',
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
