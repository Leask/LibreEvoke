"""L3.9: arithmetic on two public aggregate receipts, no topic reader."""

from hashlib import sha256
import json
from math import floor, isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
JOINT = '39adad5a81e90e09abe336250699bb7130df000cd7176ead814e848a59f82014'
TRANSPORT = 'ef6d304fb0227747aded2a636bf85fc6c0f1084f1c680a3bfe60a9fb23a3e9b6'


def read(name, digest):
    raw = (ROOT / name).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Aggregate changed')
    return json.loads(raw)


def decompose(row, draws):
    def mean(field):
        return row[field]['mean']

    target = mean('recovered') + mean('target_extra') - mean('target_harm')
    other = mean('sibling_gain') - mean('sibling_harm')
    if not isclose(target + other, mean('net'), rel_tol=0., abs_tol=1e-12):
        raise ValueError('Credit identity failed')
    # A nonnegative tie cost with zero mean vanishes in every resample.
    if mean('tie_cost') != 0 or row['tie_cost']['ci'] != [0, 0]:
        raise ValueError('Need joint samples to include nonzero ties')
    restored = target + mean('strict_cost')
    ledger = restored + other
    # Linear interpolation guarantees at least floor(q*(n-1))+1
    # values at or below each marginal quantile, not q*n rounded up.
    upper = row['net']['ci'][1] + row['strict_cost']['ci'][1]
    inside = floor(.975 * (draws - 1)) + 1
    negative = max(0, 2 * inside - draws) if upper < -1e-12 else 0
    return dict(target=target, siblings=other, net=mean('net'),
                target_after=restored, siblings_unchanged=ledger,
                undo_sibling_drops=restored + mean('sibling_gain'),
                marginal_upper_sum=upper, negative_draws_at_least=negative)


def report():
    bengali = read('l3-0-joint-results.json', JOINT)
    mandarin = read('l3-1-first-transport.json', TRANSPORT)
    draws = bengali['statistics']['Token10']['clipped']['draws']
    cases = bengali['supplement']['credit']
    if draws != 4096 or len(cases) != 8 or mandarin['exit'] != 0:
        raise ValueError('Unexpected panel')
    study = mandarin['data']['study']
    gains = {key: study['unlimited'][key] - study['same'][key]
             for key in ('pairs', 'any', 'all')}
    return dict(
        scope='Retrospective TRAIN accounting only. No new fits or selection.',
        inputs={'l3-0-joint-results.json': JOINT,
                'l3-1-first-transport.json': TRANSPORT},
        bengali=dict(draws=draws, cases={
            key: decompose(row, draws) for key, row in cases.items()
        }),
        t2=dict(errors=study['pairs'], topics=study['topics'],
                increase_in_capacity=gains,
                share_of_errors=gains['pairs'] / study['pairs'],
                remaining=study['pairs'] - study['unlimited']['pairs']),
    )


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
