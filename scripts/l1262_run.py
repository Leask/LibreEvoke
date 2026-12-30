"""Train finite policies on deletion responses without target ranking labels."""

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
from l1262_droppolicy import ARMS, AXES, FIELDS, FITS, MID, PILOT, assess, extract, fit

PREVIOUS = Path('../tokendrop-v1261')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name], SOURCE.name: PRIOR[SOURCE.name],
    PREVIOUS.name: '2adc7b23a6ccfcb96e9b1f42947d353cd71c6b1acdba937b5cdb12ce62bf18c3',
}


def config():
    files = ['l1-262-droppolicy.md', 'l1262_run.py', 'l1262_droppolicy.py', 'test_l1262.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), axes=AXES.tolist(), fields=list(FIELDS), fits=list(FITS), pilot=PILOT, mid=MID)


def features(meta, key, rows):
    path = PREVIOUS / 'data' / (key + '.npz')
    check(digest(path) == meta['hashes'][key], 'Responses')
    n = len(rows['qi'])
    with np.load(path, allow_pickle=False) as f:
        count = f['count'][:n]
        m = int(count.sum())
        return extract(rows['qi'], rows['qw'], f['original'][:n], count, f['value'][:m], f['kept'][:m])


def run(small):
    prior = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    check(prior['passed'], 'Insufficient response')
    lists = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    probes = data(PILOT if small else None)[0]
    models, history, hashes, prefix = {}, {}, {}, {}
    for src in ('es', 'jp'):
        path = LISTS / 'data' / (src + '.npz')
        check(digest(path) == lists['hashes'][src], 'Codes')
        with np.load(path, allow_pickle=False) as f:
            rows = subset(f, PILOT if small else 2048)
        x = features(prior, 'lists_' + src, rows)
        best, effects = fit(rows, x)
        prefix[src] = {k: sha256(v[:PILOT].tobytes()).hexdigest()
                       for k, v in [('x', x), ('effects', effects)]}
        if not small:
            check(receipt('smoke')['scores']['prefix'][src] == prefix[src], 'Prefix')
        mean = effects[:MID].mean((0, 3))
        mid = np.concatenate([mean, -mean], axis=1).argmax(1).tolist()
        models[src] = rows, x, best, effects, mid
    for label, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        _, x, best, effects, mid = models[src]
        rows, xt = models[dst][:2]
        xp = features(prior, 'probes_' + dst, probes[dst])
        learned, gate, info, saved = assess(rows, probes[dst], xt, xp, best)
        history[str(label)] = dict(source=src, destination=dst, middle=mid, best=best.tolist(),
                                   gate=gate, learned=learned, **info)
        print(src, dst, best, learned['full'], gate, flush=True)
        if not small:
            path = DATA / (dst + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved, x=x, xp=xp, effects=effects)
            hashes[dst] = digest(path)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.262 Finite token sensitivity', 'droppolicy', (*ARMS, 'fair'), FIELDS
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
