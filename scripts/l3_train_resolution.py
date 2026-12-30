"""Resolution of the fixed TRAIN screen, without reading any panel."""

from hashlib import sha256
import json
from math import ceil, fsum, log, sqrt
from pathlib import Path
import signal

import numpy as np

from l3_graded import D, evaluate
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_pairs import bootstrap


ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'docs/research-sae/reports/l3-1-first.json':
        '8a3cf260eae2ef0ecc2b38427111a7fec6f634a0a3fae9eaa818b171694c6494',
    'scripts/l3_train_pairs.py':
        'b1ada8a4d0e838896003055230ce5e060b60d99adb6b73275f7f26325274d855',
    'scripts/l3_graded.py':
        '5a83dcd606ec1aee9610532300b17676f3c252bc33f3f20f1d748b1cd693f5f1',
}
DRAW = 'f0f506bb03166623ff9e13d65adb2c484f4f142367b24cf4cdd8a234f08ec125'
DEPTH, GROUPS, LARGE = 1249, 1814, 233
REPEATS, PANELS = 4096, 2048
TARGET = .005
IDEAL = fsum(x * d for x, d in zip((3, 3, 3, 2, 2, 2, 0), D))
SWAPS = {'fine_first': (1, 2, 2), 'fine_tail': (9, 10, 2),
         'fine_cut': (10, 11, 2), 'fine_entry': (1, 11, 2),
         'coarse_entry': (1, 11, 0)}


def geometry():
    for name, pin in PINS.items():
        require(sha((ROOT / name).read_bytes()) == pin, 'Unexpected source')
    record = json.loads((ROOT / next(iter(PINS))).read_bytes())['draw']['receipt']
    require(sha(encode(record) + b'\n') == DRAW, 'Assignment digest')
    g = record['result']
    total = g['general']
    squares = round(total ** 2 / g['general_effective'])
    require((g['depth'], total, g['general_roots'], g['largest'], squares)
            == (DEPTH, 2048, GROUPS, LARGE, 56108), 'Assignment geometry')
    # Away from the largest root sum (c-1)(c-2)=0, hence c in {1, 2}.
    n = total - LARGE
    roots = GROUPS - 1
    require(squares - LARGE ** 2 - 3 * n + 2 * roots == 0 and n - roots == 2,
            'Not two doubletons')
    return dict(depth=DEPTH, general=total, groups=GROUPS, largest=LARGE,
                singles=roots - 2, doubles=2, sum_squares=squares)


def swap(first, second, low):
    """Tight per-topic ceiling for one strict swap only, other ranks fixed."""
    require(1 <= first < second <= 11 and low in (0, 2), 'Swap')
    scores = np.arange(11., 0., -1.)
    high, other = second - 1, first - 1
    grades = [3, 3, 3, 2, 2, 2, 0]
    grades.remove(3)
    grades.remove(low)
    labels = np.array([3, low, *grades])
    ids = np.array([high, other, *[i for i in range(11) if i not in (high, other)][:5]])

    def score():
        return evaluate([(0, scores)], 11, ids, labels, sparse=True)['ndcg10']

    before = score()
    scores[high], scores[other] = scores[other], scores[high]
    after = score()
    maximum = (3 - low) * (D[other] - (D[high] if high < 10 else 0.)) / IDEAL
    require(abs(after - before - maximum) < 1.e-14, 'Minimal slate')
    floor = ceil(TARGET * DEPTH / maximum)
    return dict(before=before, after=after, maximum=maximum, min_corrected=floor,
                feasible=floor <= DEPTH)


def draws(n, seed, reps=REPEATS):
    """Same sorted-root draws as the screen. Retain only multiplicities."""
    rng = np.random.default_rng(seed)
    witness = sha256()
    counts = np.empty((reps, n), dtype=np.int32)
    for a in range(0, reps, 128):
        batch = counts[a:a + 128]
        selected = rng.integers(n, size=batch.shape, dtype=np.int32)
        witness.update(selected.astype('<i4', copy=False).tobytes())
        for row, sample in zip(batch, selected, strict=True):
            row[:] = np.bincount(sample, minlength=n)
    expected, digest = bootstrap(np.arange(n), np.arange(n)[:, None].astype(float),
                                 seed, repeats=reps)
    require(witness.hexdigest() == digest
            and np.array_equal(counts @ np.arange(n, dtype=float) / n, expected[:, 0]),
            'Resampling changed')
    return counts, digest


def weight_envelope(counts, large):
    """Bounds simultaneous over all locations of the two doubleton roots."""
    n = counts.shape[1]
    require(n >= 3 and large > 2 and counts.dtype.kind in 'iu'
            and counts.min() >= 0 and (counts.sum(1) == n).all(), 'Bootstrap geometry')
    # The two extra members can contribute at most the two largest counts.
    extra = np.partition(counts, -2, axis=1)[:, -2:].sum(1)
    low, high = [], []
    for block in range(0, n, 64):
        k = counts[:, block:block + 64].astype(float)
        den = n + (large - 1) * k
        low.extend(np.quantile(large * k / (den + extra[:, None]), .975, axis=0))
        high.extend(np.quantile(large * k / den, .975, axis=0))
    return np.array(low), np.array(high)


def general():
    counts, pin = draws(GROUPS, 34023)
    lo, hi = weight_envelope(counts, LARGE)
    omitted = (counts == 0).sum(0)
    require(omitted.min() > .025 * (len(counts) - 1) + 1, 'Unseen omission regime')
    share = LARGE / (GROUPS + LARGE - 1 + 2)
    return dict(draws=pin, topic_weight=share,
                omitted_range=[int(omitted.min()), int(omitted.max())],
                weight975=[float(lo.min()), float(hi.max())],
                only_large_loss_limit=[.002 / hi.max(), .002 / lo.min()],
                loss_01_mean=-.01 * share,
                loss_01_lower_range=[-.01 * hi.max(), -.01 * lo.min()],
                rescue_mean=-.003 * (1. - share) + .03 * share,
                rescue_lower=-.003)


def rare(counts):
    n = counts.shape[1]
    records = []
    for wins in range(1, 9):
        changed = counts[:, :wins].sum(1)
        lower = float(np.quantile(changed, .025))
        records.append(dict(changed=wins, omitted=int((changed == 0).sum()),
                            omission_probability=(1. - wins / n) ** n,
                            lower_units=lower, positive=lower > 0))
    return records


def sign_lower(sums):
    """Compare to zero before rescaling; mirrors linear interpolation."""
    a, r = divmod(len(sums) - 1, 40)
    pair = np.partition(sums, (a, a + 1), axis=0)[a:a + 2]
    return (40 - r) * pair[0] + r * pair[1]


def simulate(counts, uniforms, amplitude, effect):
    """Integer swap-unit model; compare decisions with FP64 summation."""
    n = counts.shape[1]
    require(amplitude > 0 and effect >= 0 and uniforms.shape[0] == n,
            'Synthetic alternative')
    if effect > .25 * amplitude:
        return dict(possible=False)
    cutoff = (.25 + effect / amplitude) / 2.
    positive = scaled = changes = 0
    example = None
    for a in range(0, uniforms.shape[1], 128):
        u = uniforms[:, a:a + 128]
        signs = np.where(u < cutoff, 1., np.where(u < .25, -1., 0.))
        # Every integer partial sum is within [-1249, 1249] and exact in FP64.
        units = sign_lower(counts @ signs)
        fp = np.quantile(counts @ (signs * amplitude) / n, .025, axis=0)
        positive += int((units > 0).sum())
        scaled += int((fp > 0).sum())
        disagreement = np.flatnonzero((units > 0) != (fp > 0))
        changes += len(disagreement)
        if example is None and len(disagreement):
            j = int(disagreement[0])
            example = dict(panel=a + j, units_times_40=float(units[j]), fp=float(fp[j]))
    return dict(possible=True, probability_up=cutoff, passes=positive,
                rate=positive / uniforms.shape[1], scaled_passes=scaled,
                disagreements=changes, first=example)


def analyze():
    shape = geometry()
    scores = {k: swap(*v) for k, v in SWAPS.items()}
    counts, pin = draws(DEPTH, 34021)
    prefix = rare(counts)
    rng = np.random.default_rng(31601)
    uniforms = rng.random((PANELS, DEPTH)).T.copy()
    design = {}
    counts = counts.astype(float)
    for name, case in scores.items():
        if name == 'fine_tail':
            continue
        design[name] = {
            str(effect): simulate(counts, uniforms, case['maximum'], effect)
            for effect in (0., .001, TARGET)
        }
    return dict(synthetic=True, sources=PINS, assignment=DRAW, geometry=shape,
                ideal_minimum=IDEAL, scores=scores, rare=prefix, depth_draws=pin,
                general=general(), panels=PANELS, seed=31601, draws=REPEATS,
                pointwise_radius=sqrt(log(40.) / (2 * PANELS)), scenarios=design)


if __name__ == '__main__':
    signal.alarm(180)
    print(json.dumps(analyze(), sort_keys=True, allow_nan=False))
