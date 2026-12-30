"""Independent-panel planning scenarios, never used to score or promote a model."""

from fractions import Fraction
from hashlib import sha256
import json
from math import ceil, expm1, log, sqrt
from pathlib import Path
from statistics import NormalDist


ROOT = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
CELLS = '250b93591338dedf38f0224bd3041b1619342d1f49dbe54aaff68fea85030215'
PARENT = 'c25fda671da44d9becd48401f4cb7eca27ec0a6214a0d29c5aa08f1a1942ab4d'
TIE = Fraction(1, 10**9)
LIMITS = {'loss': (-1, 0), 'tie': (-TIE, TIE), 'gain': (0, 1)}
Z = NormalDist().inv_cdf(.975)
POWER = NormalDist().inv_cdf(.8)


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError('Source mismatch')
    return json.loads(raw, parse_float=Fraction)


def squares(n, total, lower, upper):
    """Min and max sum of squares over a box intersected with a fixed sum."""
    lower, upper, total = map(Fraction, (lower, upper, total))
    if (type(n) is not int or n < 0 or lower >= upper
            or not n * lower <= total <= n * upper):
        raise ValueError('Cell mass')
    if not n:
        return Fraction(), Fraction()
    # At a maximum, at most one value can be strictly between the endpoints.
    full, tail = divmod(total - n * lower, upper - lower)
    bound = full * upper**2 + (n - full) * lower**2
    if tail:
        bound += (lower + tail)**2 - lower**2
    return total**2 / n, bound


def dispersion(cells, n, column, mean):
    """Each published cell sum is divided by the full topic count."""
    keys = {a + '_' + b for a in LIMITS for b in LIMITS}
    if (set(cells) != keys or n <= 0 or column not in (0, 1)
            or sum(row['n'] for row in cells.values()) != n):
        raise ValueError('Coverage')
    low = high = aggregate = Fraction()
    for name, row in cells.items():
        bounds = LIMITS[name.split('_')[column]]
        total = n * row['net'][column]
        a, b = squares(row['n'], total, *bounds)
        low += a
        high += b
        aggregate += total
    center = aggregate / n
    if abs(center - mean) > Fraction(1, 10**12):
        raise ValueError('Mean mismatch')
    return low / n - center**2, high / n - center**2


def units(variance, effect, floor, point=None):
    """Nominal marginal design only. No family or cross-metric replication."""
    if variance < 0 or effect <= floor or (point is not None and effect <= point):
        raise ValueError('Infeasible planning alternative')
    scale = (Z + POWER) / (effect - floor)
    if point is not None:
        scale = max(scale, POWER / (effect - point))
    return max(1, ceil(float(variance) * scale**2))


def panel(profiles):
    if not profiles:
        raise ValueError('Missing profiles')
    # Equal sample size per domain. Var(macro) = sum(v_j) / (d^2 * n).
    def range_for(k, *thresholds):
        v = [sum(row[k][i] for row in profiles) / len(profiles)**2 for i in (0, 1)]
        return [units(x, *thresholds) for x in v]

    rank = range_for('ndcg', .0075, 0, .005)
    recall = range_for('recall', 0, -.002)
    drift = range_for('recall', -.001, -.002)
    return dict(domains=len(profiles), per_domain=dict(rank=rank, recall=recall,
                                                       recall_drift=drift))


def rare(n):
    if type(n) is not int or n < 1:
        raise ValueError('Family count')
    return dict(families=n, zero_at_boundary=float(Fraction(499, 500)**n),
                upper_if_zero=-expm1(log(.025) / n))


def budget():
    root = read(ROOT / 'l3-23-priority.json', CELLS)['primary']
    parent = read(ROOT / 'l2-72c-transfer.json', PARENT)
    if root['parent'] != PARENT or set(root['domains']) != {'Antique', 'FiQA'}:
        raise ValueError('Parent')
    raw = {}
    for key, n in [('Antique', 1455), ('FiQA', 3096)]:
        d = root['domains'][key]
        if d['n'] != n:
            raise ValueError('Topic count')
        arms = parent['domains'][key]['arms']
        raw[key] = {}
        for i, metric in enumerate(('ndcg', 'recall')):
            observed = arms['Full'][metric] - arms['Semantic'][metric]
            if abs(observed - d['mean_delta'][i]) > Fraction(1, 10**12):
                raise ValueError('Comparator order')
            raw[key][metric] = dispersion(d['cells'], n, i, observed)
    by_domain = {k: panel([row]) for k, row in raw.items()}
    threshold = ceil(log(.025) / log(.998))
    if not 40 * 499**threshold <= 500**threshold:
        raise ValueError('Threshold not sufficient')
    if 40 * 499**(threshold - 1) <= 500**(threshold - 1):
        raise ValueError('Threshold not minimal')
    return dict(
        source=CELLS, parent=PARENT,
        sd={k: {m: list(map(sqrt, v)) for m, v in row.items()} for k, row in raw.items()},
        single=by_domain, balanced=panel(list(raw.values())),
        minimum_zero=threshold,
        rare=[rare(n) for n in (261, 480, 1249, 1814, 2048)],
        twenty_per_family=rare(100),
    )


if __name__ == '__main__':
    print(json.dumps(budget(), sort_keys=True, allow_nan=False))
