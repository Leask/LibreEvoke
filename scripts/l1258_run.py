"""Distill human votes into a sparse ordered-pair model."""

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
from l1246_run import INPUTS as PRIOR, LISTS, subset
from l1258_atomridge import ARMS, FIELDS, MID, PILOT, assess, encode, fit, rank

TEACHER = Path('../farvote-v1251')
PREVIOUS = Path('../slotmix-v1257')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name],
    SOURCE.name: PRIOR[SOURCE.name],
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    PREVIOUS.name: '1e40fc773b2fd3c13dcf0e5f7a7e8b373b5f60c926fb19dead679cd6190b45cd',
}


def config():
    files = ['l1-258-atomridge.md', 'l1258_run.py', 'l1258_atomridge.py', 'test_l1258.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not any(json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['decision'].values()),
          'Previous screen')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, mid=MID)


def inputs(loc, small):
    n = PILOT if small else 2048
    for folder in (LISTS, TEACHER):
        meta = json.loads((folder / 'results/fit.json').read_text())['scores']
        check(digest(folder / 'data' / (loc + '.npz')) == meta['hashes'][loc], 'Data')
    with np.load(LISTS / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        rows = subset(f, n)
    with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        y = f['axes'][:n].mean(1)[:, [0, 2]].transpose(0, 2, 1).copy()
    return rows, y


def run(small):
    probes = data(PILOT if small else None)[0]
    sites = {k: inputs(k, small) for k in ('es', 'jp')}
    history, hashes, prefix = {}, {}, {}
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        source, y = sites[src]
        target = sites[dst][0]
        train = dict(ids=source['qi'], votes=y)
        prefix[src] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in train.items()}
        mid = {}
        if not small:
            check(prefix[src] == receipt('smoke')['scores']['prefix'][src], 'Pilot')
            early = fit(source['qi'][:MID], y[:MID])[0]
            part = subset(target, MID)
            mid = rank(part, encode(part['qi'], part['qw'], early)[0])[0]
        params, dual, size = fit(source['qi'], y)
        learned, gate, info, saved = assess(target, probes[dst], params)
        history[str(index)] = dict(source=src, destination=dst, size=size, middle=mid, **info,
                                   gate=gate, learned=learned)
        print(src, dst, size, learned['context'], gate, flush=True)
        if not small:
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **train, dual=dual, stat=params[0], **saved)
            hashes[dst] = digest(fp)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.258 Atom-conditioned preference ridge', 'atomridge', (*ARMS, 'fair'), FIELDS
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
