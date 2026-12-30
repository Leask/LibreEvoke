"""Measure transfer of per-end exclusivity before changing postings."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import prepare
from l154_run import data
from l155_run import teachers
from l156_response import hits
from l164_run import panel
from l168_run import states
from l172_diagonal import SPEC, dictionary
from l175_ordinal import ordinal
from l183_conditional import coverage, rectangles
from l189_exclusive import ARMS, SEED, covariates, evaluate, geometry, regress, targets, weights

PARENT = '3743dd6bd66df812e0ce1d1f6d031c638a7ab045fdad299e876adfb5452d1dea'
CONTROL = 'c75c18b67dec395e17cc320bac33de55867be1d1b3aa92071cae8b966dfc49d6'


def config():
    files = ['l1-89-exclusive.md', 'l189_exclusive.py', 'l189_run.py', 'test_l189.py']
    check(digest(Path('../corners-v188/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../conditional-v183/results/fit.json')) == CONTROL, 'Exposure')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, control=CONTROL, model=SPEC['sha256'], seed=SEED)


def catalog(db):
    orig = panel(db)[0]
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    grade = ordinal(orig, raw['rows'])
    qwen, dense = teachers(db)
    valid = (grade >= 0) & np.isfinite(qwen) & np.isfinite(dense)
    cat = np.flatnonzero(valid)
    cat = cat[np.argsort(orig[cat, 0], kind='stable')]
    pairs = []
    for ix in np.split(cat, np.flatnonzero(np.diff(orig[cat, 0])) + 1):
        i, j = np.triu_indices(len(ix), 1)
        pairs.append(np.c_[ix[i], ix[j]])
    a, b = np.concatenate(pairs).T
    keep = raw['family'][orig[a, 1]] != raw['family'][orig[b, 1]]
    rect = rectangles(orig, raw['family'], db['group'], valid, a[keep], b[keep])
    check((db['block'][rect] == db['block'][rect[:, :1]]).all(), 'Block leak')
    with chdir('../conditional-v183'):
        ref = receipt('fit')['scores']['history']
    for k, hp in ref.items():
        block = db['block'] == int(k)
        rows = rect[block[rect[:, 0]]]
        dual = db['dual'][block[db['dual'][:, 0]]]
        check(coverage(rows, dual, orig, db['group']) == hp['held'], 'Panel drift')
    return rect


def metrics(y, output, mass, group):
    return {k: evaluate(y, v, mass, group) for k, v in output.items()}


def run(small):
    idle()
    db = prepare()
    rect = catalog(db)
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    hit = hits(q, d, keys)
    used, count, y = targets(rect, hit[0], hit[1], len(keys))
    row, atom, left, right = [v[used] for v in hit]
    group = db['group'][row]
    mass = left.astype(float) * right * count
    blocks = db['block'][row]
    sides = ('query', 'document')
    extra = {}
    head = dictionary()[0]
    idle()
    torch.use_deterministic_algorithms(True)
    head = torch.nn.functional.normalize(head.cuda())
    for i, side in enumerate(sides):
        mat, names = (q, ids) if i == 0 else (d, np.unique(db['ids']))
        context = states(mat, names, side)
        extra[side] = geometry(mat, keys[row, i], atom, context, head, SEED + i)
        del context
    history = {}
    output = {side: {a: np.full(len(y), np.nan) for a in ARMS} for side in (*sides, 'joint')}
    for fold in ([1] if small else np.unique(blocks)):
        held = blocks == fold
        train = ~held
        support = db['block'] != fold
        wt = weights(group[train], mass[train])
        hp = history[str(fold)] = dict(n=int(held.sum()), count=int(count[held].sum()))
        for i, side in enumerate(sides):
            mat, val = (q, left) if i == 0 else (d, right)
            train_ids = np.unique(keys[support, i])
            check(not np.intersect1d(train_ids, keys[~support, i]).size, 'Text leak')
            x = covariates(mat, train_ids, keys[row, i], atom, val)
            hp[side] = {}
            for arm in ARMS:
                design = None if arm == 'constant' else x
                if arm in extra[side]:
                    design = np.column_stack((x, extra[side][arm]))
                pred, hp[side][arm] = regress(design, y[:, i], wt, train)
                output[side][arm][held] = pred[held]
        for a in ARMS:
            output['joint'][a][held] = output['query'][a][held] * output['document'][a][held]
        hp['held'] = metrics(y[held, 2], {a: v[held] for a, v in output['joint'].items()},
                             mass[held], group[held])
        print(fold, {a: round(v['component'][0], 6) for a, v in hp['held'].items()})
    keep = blocks == 1 if small else np.ones(len(y), bool)
    report = {name: metrics(y[keep, i], {a: v[keep] for a, v in by.items()},
                            mass[keep], group[keep]) for i, (name, by) in enumerate(output.items())}
    return dict(history=history, metrics=report, rectangles=len(rect), n=int(keep.sum()),
                count=int(count[keep].sum()), peak=torch.cuda.max_memory_allocated())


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.89 Anticipate exclusivity',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('query', 'document', 'joint'):
            for key, stats in report['metrics'][name].items():
                value = stats['component'][0]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
