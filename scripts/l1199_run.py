"""Check literal replacement support and nonliteral votes on TRAIN only."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l123_run import prepare
from l126_witness import texts
from l143_phrases import tokens
from l1120_crossfit import check_split
from l1199_termbridge import DRAWS, FIELDS, SEED, average, design, measure, transport

SHA = 'c86cf22b9fe99538587aae2e04b255ed7d845df8b7fb129a83bfb477f31ed457'


def config():
    files = ['l1-199-termbridge.md', 'l1199_termbridge.py', 'l1199_run.py', 'test_l1199.py']
    check(digest(Path('../replayfit-v1198/results/fit.json')) == SHA, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={'replayfit-v1198': SHA}, fields=list(FIELDS), seed=SEED, draws=DRAWS)


def segregated(keys, index):
    for col in keys.T:
        check(len(np.unique(np.c_[col, index], axis=0)) == len(np.unique(col)), 'Cross-link ID')


def run(small):
    db = prepare()
    keys, queries, titles = texts(db)
    history, cache = {}, {}
    for i in ([0] if small else range(5)):
        take = check_split(db, keys, [i])
        rows = db['dual'][~take[db['dual'][:, 0]]]
        check(not take[rows].any(), 'Mixed panel')
        group = db['group'][rows[:, 0]]
        check((db['group'][rows] == group[:, None]).all(), 'Mixed group')
        index, pool = average(group, db['links'])
        segregated(keys[rows.ravel()], np.repeat(index, 4))
        qids = keys[rows[:, ::2], 0]
        docs = keys[rows[:, ::2], 1]
        check(np.array_equal(keys[rows[:, 1::2], 1], docs[:, ::-1]), 'Reversal')
        words = {j: set(tokens(queries[j])) for j in np.unique(qids)}
        items = {j: set(tokens(titles[j])) for j in np.unique(docs)}
        z, coverage = design(words, items, qids, docs, index)
        votes, reach = transport(z, index, pool)
        lex = (db['bm'][rows[:, ::2]] - db['bm'][rows[:, 1::2]]).sum(1)
        summary, raw = measure(lex, votes, pool, SEED + i)
        info = dict(**summary, **coverage, reach=int(reach.sum()), coords=z.shape[1])
        history[str(i)] = info
        print('excluded', i, info, flush=True)
        for name, a in dict(**raw, reach=reach, group=group, index=index).items():
            cache[name + '_' + str(i)] = a
    output = dict(history=history, passed=all(x['passed'] for x in history.values()))
    if not small:
        check(receipt('smoke')['scores']['history']['0'] == history['0'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **cache)
        output['data'] = digest(path)
    return output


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.199 Off-diagonal term transfer',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for field in FIELDS:
                value = record[field]
                expected.setdefault('bridge-' + field, []).append(value)
                task.get_logger().report_scalar('bridge', field, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
