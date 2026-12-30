"""Bound local source-compatible repairs using signed TRAIN codes."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1200_locales import LOCALES
from l1211_separate import CHUNK
from l1212_run import SOURCE, SHA, prefix
from l1214_veto import evaluate

FAN = Path('../rayfan-v1213')
PARENT = 'b87f29fe98b23dfbb63c0cdd40988ecbcc00956b705e3cf4587fcf6967de2565'


def config():
    files = ['l1-214-veto.md', 'l1214_veto.py', 'l1214_run.py', 'test_l1214.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Input')
    check(digest(FAN / 'results/fit.json') == PARENT, 'Bound')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={SOURCE.name: SHA, FAN.name: PARENT}, chunk=CHUNK)


def run(small):
    fan = json.loads((FAN / 'results/fit.json').read_text())['scores']
    source = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == source['hashes'][loc], 'Inputs')
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        path = FAN / 'data' / (loc + '.npy')
        check(digest(path) == fan['hashes'][loc], 'Mixture bounds')
        archive = np.load(path, allow_pickle=False)
        start[loc], steps = evaluate(prefix(data), archive[:2 * CHUNK])
        if small:
            print(loc, start[loc]['n'], start[loc]['passed'], flush=True)
            continue
        check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot')
        info, saved = evaluate(data, archive)
        for key, value in steps.items():
            check(np.array_equal(value, saved[key][:len(value)]), 'Prefix')
        ref = fan['history'][loc]['counts']
        check(info['counts']['grid'] == ref['grid'], 'Grid')
        check(info['counts']['positive'] == ref['human_fan'], 'Positive')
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
