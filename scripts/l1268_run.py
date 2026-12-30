"""Train a query-only diagonal head and test each opposite market."""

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
from l1239_run import MODEL, SPEC, head
from l1246_run import INPUTS as PRIOR, LISTS, subset
from l1268_coordfit import ARMS, FIELDS, MID, PILOT, assess, encode, fit, rank, SLOTS

TEACHER = Path('../farvote-v1251')
MIX = Path('../lexreplay-v1264')
PREVIOUS = Path('../signblend-v1267')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name],
    SOURCE.name: PRIOR[SOURCE.name],
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    MIX.name: '1243bafb9ce57c08c8d8170ab793f11e6cf121292d7ec41bc9fe4b636ab0afa5',
    PREVIOUS.name: 'f858d12fb5635485719b88e9dadee43fc269136302be71912aed5f0bc0517268',
}


def config():
    files = ['l1-268-coordfit.md', 'l1268_run.py', 'l1268_coordfit.py', 'test_l1268.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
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
    path = MIX / 'data' / (loc + '.npz')
    mix = json.loads((MIX / 'results/fit.json').read_text())['scores']
    check(digest(path) == mix['hashes'][loc], 'Lexical scores')
    with np.load(path, allow_pickle=False) as f:
        mixture = f['lex'][:len(rows['grade'])], f['scale'], f['values'][:n]
    return rows, y, mixture


def run(small):
    probes = data(PILOT if small else None)[0]
    sites = {k: inputs(k, small) for k in ('es', 'jp')}
    history, hashes, prefix = {}, {}, {}
    bank = head()[0]
    models = {}
    for src, (source, y, _) in sites.items():
        ids, w = source['qi'], source['qw']
        initial = fit(ids[:PILOT], w[:PILOT], bank, y[:PILOT])
        prefix[src] = sha256(initial.tobytes()).hexdigest()
        if small:
            models[src] = (initial, None)
        else:
            check(prefix[src] == receipt('smoke')['scores']['prefix'][src], 'Pilot')
            early = fit(ids[:MID], w[:MID], bank, y[:MID])
            models[src] = (fit(ids, w, bank, y), early)
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        target, _, mixture = sites[dst]
        params, early = models[src]
        mid = {}
        if not small:
            part = subset(target, MID)
            actions = encode(part['qi'], part['qw'], bank, early)[0]
            out = rank(part, dict(zip(SLOTS, actions.values(), strict=True)))[0]
            mid = {k: out[t] for k, t in zip(ARMS, SLOTS, strict=True)}
        learned, gate, tests, saved = assess(target, probes[dst], bank, params, mixture)
        history[str(index)] = dict(source=src, destination=dst, middle=mid, tests=tests, gate=gate, learned=learned)
        print(src, dst, learned['coord'], gate, flush=True)
        if not small:
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, params=params, early=early, **saved)
            hashes[dst] = digest(fp)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.268 Coordinate supervision', 'coordfit', (*ARMS, 'fair'), FIELDS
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
