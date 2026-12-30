"""Check matched-bank replication before using any grades."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l1239_run import head, MODEL, SPEC
from l1246_intervene import moments
from l1246_run import LISTS, INPUTS as PRIOR
from l1249_credit import describe
from l1254_run import BANK, INPUTS as CERT, matrices, scores
from l1255_coact import ARMS, PILOT, RANK, SEED, evaluate

CLEAN = Path('../bankclosure-v1254')
INPUTS = {
    BANK.name: CERT[BANK.name],
    LISTS.name: PRIOR[LISTS.name],
    CLEAN.name: '0b682fa9651bf8a40580c907914217f238d9ecacac185c3eb43241b0608fe47d',
}


def config():
    files = ['l1-255-coact.md', 'l1255_coact.py', 'l1255_run.py', 'test_l1255.py']
    for k, h in INPUTS.items():
        check(digest(Path('..') / k / 'results/fit.json') == h, 'Input')
    check(digest(MODEL) == SPEC['sha256'], 'Encoder head')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                model=SPEC['sha256'], seed=SEED, pilot=PILOT, rank=RANK, arms=list(ARMS))


def clean():
    audit = scores(CLEAN)
    cert = CLEAN / 'data/certificate.npz'
    check(audit['passed'] and digest(cert) == audit['archive'], 'Bank audit')
    with np.load(cert, allow_pickle=False) as f:
        use = f['keep']
        check(not np.take_along_axis(f['flags'], use, axis=1).any(), 'Blocked item')
        check(np.unique(np.take_along_axis(f['family'], use, axis=1)).size == use.size, 'Family')
    original = matrices()
    return [v[rows] for v, rows in zip(original, use, strict=True)]


def run(small):
    rows = clean()
    stats = [moments([v]) for v in rows]
    banks = [v.astype(float).tocsc() for v in rows]
    model = head()
    history, hashes, prefix = {}, {}, {}
    for loc in ('es', 'jp'):
        path = LISTS / 'data' / (loc + '.npz')
        check(digest(path) == scores(LISTS)['hashes'][loc], 'Queries')
        n = PILOT if small else 2048
        with np.load(path, allow_pickle=False) as f:
            ids, w = f['qi'][:n], f['qw'][:n].astype(float)
        check(len(ids) == n, 'Query count')
        x = np.stack([describe(ids, w, model, m) for m in stats])
        record, saved = evaluate(banks, ids, x)
        history[loc] = record
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        print(loc, record['score'], record['passed'], flush=True)
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            path = DATA / (loc + '.npz')
            with path.open('xb') as out:
                np.savez(out, **saved)
            hashes[loc] = digest(path)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(h['passed'] for h in history.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    target = OUT / (mode + '.json')
    check(not target.exists(), 'Existing inventory')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Pilot drift')
        check(run(True) == receipt('smoke')['scores'], 'Pilot replay')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
