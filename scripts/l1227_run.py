"""Attribute learned direction using locked TRAIN movement vectors."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1227_signlift import METRICS, analyze

OLD = Path('../queryfield-v1226b')
PARENT = 'c68329ec37a8adcb6a2374f71e8071e71932dae78e9f47e54964215909b6dccb'


def config():
    files = ['l1-227-signlift.md', 'l1227_run.py', 'l1227_signlift.py', 'test_l1227.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT}
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files}, chunk=CHUNK)


def run(small):
    rows, _ = data(CHUNK if small else None)
    parent = json.loads((OLD / 'results/fit.json').read_text())['scores']
    history, prefix, hashes = {}, {}, {}
    for record in parent['history'].values():
        loc, dst = record['source'], record['destination']
        path = OLD / 'data' / (loc + '.npz')
        check(digest(path) == parent['hashes'][loc], 'Locked directions')
        size = 2 * len(rows[dst]['target'])
        with np.load(path, allow_pickle=False) as f:
            cache = {k: f[k][:size] for k in f.files if k.startswith(('step_', 'margin_'))}
        result, saved = analyze(rows[dst], cache)
        history[dst] = result
        prefix[dst] = {k: sha256(x[:CHUNK].tobytes()).hexdigest() for k, x in saved.items()}
        print(loc, dst, result, flush=True)
        if not small:
            for k in METRICS:
                for key, arm in (('base', 'base'), ('actual', 'full'), ('reverse', 'reverse')):
                    check(result['metrics'][k][key] == record['scores'][arm][k], 'Prior totals')
            check(prefix[dst] == receipt('smoke')['scores']['prefix'][dst], 'Pilot mismatch')
            path = DATA / (dst + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[dst] = digest(path)
    check(set(history) == {'es', 'jp'}, 'Market coverage')
    return dict(history=history, hashes=hashes, prefix=prefix, passed=all(t['passed'] for t in history.values()))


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
