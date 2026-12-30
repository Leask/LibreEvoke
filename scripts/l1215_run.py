"""Run source-only local voting without access to target-aware movements."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1211_separate import CHUNK
from l1212_run import SOURCE, SHA, prefix
from l1215_localvote import evaluate

GATE = Path('../veto-v1214')
PARENT = '65e2f05cc38e291674dbc182f233a089ae0333c1c31b14f0237f50e95853d0e0'


def config():
    files = ['l1-215-localvote.md', 'l1215_localvote.py', 'l1215_run.py', 'test_l1215.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Input')
    check(digest(GATE / 'results/fit.json') == PARENT, 'Bound')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={SOURCE.name: SHA, GATE.name: PARENT}, chunk=CHUNK)


def run(small):
    check(json.loads((GATE / 'results/fit.json').read_text())['scores']['passed'], 'Not qualified')
    source = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == source['hashes'][loc], 'Inputs')
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in ('qi', 'qw', 'di', 'dw', 'labels', 'step', 'target')}
        start[loc], steps = evaluate(prefix(data))
        if small:
            print(loc, start[loc]['n'], start[loc]['passed'], flush=True)
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        info, saved = evaluate(data)
        for key, value in steps.items():
            check(np.array_equal(value, saved[key][:len(value)]), 'Prefix')
        ref = source['history'][loc]
        check(info['scores']['base'] == ref['scores']['base'], 'Base')
        check(info['own']['base'] == ref['own']['base'], 'Own')
        history[loc] = info
        out = DATA / (loc + '.npz')
        with out.open('xb') as f:
            np.savez(f, **saved)
        hashes[loc] = digest(out)
        print(loc, info['n'], info['passed'], flush=True)
    if small:
        return dict(start=start)
    return dict(start=start, history=history, hashes=hashes,
                passed=all(v['passed'] for v in history.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    target = OUT / (mode + '.json')
    check(not target.exists(), 'Existing inventory')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Pilot drift')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
