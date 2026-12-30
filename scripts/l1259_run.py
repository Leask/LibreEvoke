"""Freeze the evaluation groups along the training curve."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE
from l1216_run import data
from l1258_atomridge import fit
from l1258_run import INPUTS as PRIOR
from l1259_marketcurve import ARMS, FIELDS, SITES, SIZES, gate, replay, response

PREVIOUS = Path('../atomridge-v1258')
INPUTS = {
    SOURCE.name: PRIOR[SOURCE.name],
    PREVIOUS.name: 'b4c679042ca477e18574c1ccb95f55925476d833698d521ffb2a341d244f3ab0',
}


def config():
    files = ['l1-259-marketcurve.md', 'l1259_run.py', 'l1259_marketcurve.py', 'test_l1259.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), sizes=list(SIZES), sites=list(SITES))


def compare(old, ref, params, dual, info, saved):
    check(np.array_equal(old['dual'], dual) and np.array_equal(old['stat'], params[0]), 'Model')
    check(np.array_equal(old['probe'], saved['signal']), 'Probe output')
    for i, k in enumerate(ARMS):
        check(np.array_equal(old['step_' + k], saved['actions'][:, i]), 'Budget replay')
    for k, scores in info['learned'].items():
        check(all(ref[k][f] == scores[f] for f in FIELDS[:3]), 'Counts')


def run(small):
    prior = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    probes = data(None)[0]
    check([len(v['target']) for v in probes.values()] == [314, 404], 'Fixed groups')
    oracle = {k: response(v) for k, v in probes.items()}
    history, hashes, prefix, cells = {}, {}, {}, {}
    for label in ('0', '1'):
        ref = prior['history'][label]
        src, dst = ref['source'], ref['destination']
        path = PREVIOUS / 'data' / (dst + '.npz')
        check(digest(path) == prior['hashes'][dst], 'Archive')
        with np.load(path, allow_pickle=False) as old:
            ids, votes = old['ids'], old['votes']
            for n in SIZES[:1] if small else SIZES:
                params, dual, size = fit(ids[:n], votes[:n])
                for site in SITES:
                    info, saved = replay(probes[site], params, oracle[site])
                    key = f'{src}_{site}_{n}'
                    cells[src, site, n] = info['learned']
                    history[str(len(history))] = dict(source=src, destination=site, n=n, size=size, **info)
                    record = dict(dual=dual, stat=params[0], **saved)
                    if n == SIZES[0]:
                        prefix[key] = {k: sha256(v.tobytes()).hexdigest() for k, v in record.items()}
                        if not small:
                            check(receipt('smoke')['scores']['prefix'][key] == prefix[key], 'Pilot')
                    if n == SIZES[-1] and site == dst:
                        compare(old, ref['learned'], params, dual, info, saved)
                    print(key, info['learned']['context'], flush=True)
                    if not small:
                        fp = DATA / (key + '.npz')
                        with fp.open('xb') as stream:
                            np.savez(stream, **record)
                        hashes[key] = digest(fp)
    decision = {}
    if not small:
        for site, other in (SITES, SITES[::-1]):
            decision[site] = gate(cells[site, site, SIZES[-1]], cells[other, site, SIZES[-1]],
                                  cells[site, site, SIZES[0]])
    return dict(history=history, hashes=hashes, prefix=prefix, decision=decision,
                passed=not small and all(all(g.values()) for g in decision.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.259 Market and supervision scale', 'marketcurve', (*ARMS, 'fair'), FIELDS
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
