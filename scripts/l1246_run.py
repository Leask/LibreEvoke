"""Fit finite intervention models on disjoint TRAIN lists."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1132_anchorbank import replay
from l1212_run import SOURCE, SHA
from l1216_run import data
from l1246_intervene import (
    ARMS, FIELDS, MID, PILOT, SEED, evaluation, fit, means, moments, rank_lists, training,
)

BANK = Path('../anchorbank-v1132')
LISTS = Path('../listcodes-v1245')
INPUTS = {
    SOURCE.name: SHA,
    BANK.name: '31fd1c716bc76f5acd607604206c5bef13ea8786597ea8e24c1c0e591079663e',
    LISTS.name: '48fb3762447434cb33981a74d7a7e74b89f03ed5d290e4742435eb45fff6eb43',
}


def config():
    files = ['l1-246-intervene.md', 'l1246_run.py', 'l1246_intervene.py', 'test_l1246.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                seed=SEED, arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, mid=MID)


def background():
    report = json.loads((BANK / 'results/fit.json').read_text())['scores']['info']
    return moments([replay(BANK / 'data' / ('fit-' + k + '.npz'), report[k])
                    for k in ('a-document', 'b-document')])


def subset(rows, n):
    m = int(rows['length'][:n].sum())
    return {k: rows[k][:(m if k in ('di', 'dw', 'grade') else n)]
            for k in ('di', 'dw', 'grade', 'qi', 'qw', 'step', 'accuracy', 'ndcg', 'length')}


def run(small):
    prior = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    check('reflect' in prior['decision']['split'] and prior['decision']['full'], 'No transfer inventory')
    bank = background()
    probes = data(PILOT if small else None)[0]
    slates = {}
    for loc in ('es', 'jp'):
        fp = LISTS / 'data' / (loc + '.npz')
        check(digest(fp) == prior['hashes'][loc], 'Codes')
        with np.load(fp, allow_pickle=False) as f:
            slates[loc] = subset(f, PILOT if small else len(f['length']))
    history, hashes, prefix = {}, {}, {}
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        sources, targets = slates[src], slates[dst]
        n = len(sources['length'])
        check(n == len(targets['length']), 'Balanced')
        first = training(subset(sources, PILOT), bank)
        prefix[src] = {k: sha256(x.tobytes()).hexdigest() for k, x in first.items()}
        middle = {}
        if not small:
            check(prefix[src] == receipt('smoke')['scores']['prefix'][src], 'Pilot')
            mid = training(subset(sources, MID), bank)
            interim, active = fit(mid, MID)
            check(all(np.array_equal(mid[k][:PILOT], x) for k, x in first.items()), 'Intermediate')
            scores, _ = rank_lists(subset(targets, MID), bank, interim)
            middle = dict(active=active, scores=means(scores))
            print(src, 'mid', active, flush=True)
            rows = training(sources, bank)
            check(all(np.array_equal(rows[k][:MID], x) for k, x in mid.items()), 'Full')
        else:
            rows = first
        params, active = fit(rows, n)
        info, saved = evaluation(targets, probes[dst], bank, params)
        values, _ = rank_lists(sources, bank, params)
        record = dict(source=src, destination=dst, active=active, middle=middle,
                      training=means(values), beta={k: v.tolist() for k, v in params.items()}, **info)
        history[str(index)] = record
        print(src, dst, info['learned']['joint'], info['gate'], flush=True)
        if not small:
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **rows, **saved, in_sample=values, bank=bank)
            hashes[dst] = digest(fp)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.246 Paired interventions', 'intervene', (*ARMS, 'fair'), FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    check(run(True) == receipt('smoke')['scores'], 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for arm in arms:
                for field in fields:
                    key = arm + '_' + field
                    value = record['learned'][arm][field]
                    expected.setdefault(series + '-' + key, []).append(value)
                    task.get_logger().report_scalar(series, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
