"""Evaluate synthesized contrasts at a fixed posting footprint."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l110_fresh import fingerprint
from l115_run import inputs
from l123_run import compare, margins, prepare
from l127_router import match
from l135_run import breakdown, polarity
from l143_run import dataset, sketches
from l144_synthesis import ARMS, SEED, SKETCHES, compile_codes, encode

PARENT = '2402134912f03c3f9f77cd7ca7910ed3bf5cf37a0c3e4011b251a40be3d8c66e'


def config():
    files = ['l1-44-synthesis.md', 'l144_synthesis.py', 'l144_run.py', 'test_l144.py']
    check(digest(Path('../phrases-v143/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def run(small):
    import torch

    idle()
    db = prepare()
    with chdir('../exchange-v115'):
        src, _, _, _, _ = inputs()
    data = dataset(db)
    keys, pool, _, _, _, fold, peer = data
    with chdir('../phrases-v143'):
        previous = receipt('fit')['scores']['weights']
    scores = {k: np.full(len(keys), np.nan) for k in ARMS}
    scores['frozen'] = db['sem'] + db['bm']
    stats = {}
    idle()
    model, tok = load_model()
    for block in ([1] if small else np.unique(fold)):
        items, w = sketches(data, block)
        for name, v in w.items():
            check(np.allclose(v, previous[str(block)][name], atol=1.e-9, rtol=0.), 'Head drift')
        local = np.flatnonzero(fold == block)
        other = np.searchsorted(local, peer[local])
        check(np.array_equal(local[other], peer[local]), 'Peer crossing')
        ids = pool[local]
        lines = {k: [' '.join(items[j][k]) for j in ids] for k in SKETCHES}
        strings = sorted(set().union(*lines.values()))
        position = {v: i for i, v in enumerate(strings)}
        codes = encode(strings, model, tok)
        qs = {k: codes[[position[s] for s in rows]] for k, rows in lines.items()}
        d = db['docs'][ids].astype(float)
        models, counts = compile_codes(qs, d, other, block)
        stats[str(block)] = dict(actions=counts, texts=fingerprint(strings), n=len(strings))
        print(block, len(strings), counts)
        ix = np.unique(db['dual'][db['block'][db['dual'][:, 0]] == block])
        test = np.column_stack([keys[ix, 0], np.searchsorted(ids, keys[ix, 1])])
        check(np.allclose(match(src[0][0], d, test), db['sem'][ix], atol=1.e-12, rtol=0.),
              'Semantic drift')
        for k, code in models.items():
            scores[k][ix] = match(src[0][0], code, test) + db['bm'][ix]
    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in scores.items()}
    base = polarity(m['frozen'])
    detail = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
    result = compare(m, g, db['links'], True)
    check(result['arms']['frozen']['wins'] == (98 if small else 3040), 'Baseline')
    print({k: round(v['mean'] * 100, 4) for k, v in result['arms'].items()})
    return dict(dual=result, detail=detail, stats=stats, peak=torch.cuda.max_memory_allocated())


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.44 Synthetic intent',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'polar'):
            for key, stats in report['dual']['arms'].items():
                value = stats['mean'] if name == 'dual' else report['detail'][key]['polar']['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
