"""Read only reciprocal development scores and reconstruct each panel."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l1132_anchorbank import roster
from l1134_supervision import judgments, supply
from l1135_inject import intake
from l1139_reciprocal import ARMS, panels, stamp
from l1139_run import INPUTS
from l1140_radial import assess

ORIGIN = Path('../reciprocal-v1139')
LOCK = {
    'reciprocal-v1139': '3f20c84756e61cdbc558cd7171041362b9285ec9ce85b4a4fa86cb8067e8dd87',
    'inject-v1135': INPUTS['inject-v1135'],
    'supervision-v1134': INPUTS['supervision-v1134'],
}


def inputs(key):
    file = Path('..') / key / 'results' / 'fit.json'
    check(digest(file) == LOCK[key], 'Receipt drift')
    return json.loads(file.read_text())['scores']


def config():
    files = ['l1-140-radial.md', 'l1140_radial.py', 'l1140_run.py', 'test_l1140.py']
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs=LOCK)


def source():
    old = inputs('reciprocal-v1139')
    hist = inputs('inject-v1135')['history']
    base = inputs('supervision-v1134')
    for i, (key, bank) in enumerate(zip('ab', roster(), strict=True)):
        y = judgments(bank)
        check(supply(y) == base['banks'][i], 'Census')
        pairs, noise = intake(y, base['budget'], i)
        for h in hist.values():
            check(h['models']['source_' + key]['selection'] == stamp(pairs), 'Source')
            check(h['models']['null_' + key]['selection'] == stamp(noise), 'Placebo')
        file = ORIGIN / 'data' / ('fit-' + key + '.npz')
        check(digest(file) == old[key]['sha'], 'Frozen scores')
        with np.load(file, allow_pickle=False) as z:
            v = z['scores']
        check(v.shape == (2, 5, len(ARMS), y.size), 'Score layout')
        yield key, y, panels(y, pairs), v, old[key]


def run(small):
    out = {}
    for key, y, ix, v, prior in source():
        def probe(x, pilot):
            return {name: assess(x[j], y, ix, prior[name], pilot)
                    for j, name in enumerate(['grid', 'headed'])}

        first = probe(v[:, 1:2], True)
        if small:
            out[key] = first
        else:
            check(first == receipt('smoke')['scores'][key], 'Smoke replay')
            out[key] = probe(v, False)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, list(scores))


if __name__ == '__main__':
    main()
