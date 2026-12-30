"""Exact reduction for the locked TRAIN gates, not the descriptive contrasts."""

from fractions import Fraction
from hashlib import sha256

import numpy as np

from l3_supply import require
from l3_train_pairs import METRICS, SEEDS, decision, screen


def _totals(inverse, count, signed):
    """Lift finite binary64 scores to one integer scale before cancellation."""
    terms = [[float(x).as_integer_ratio() for x in row] for row in signed]
    scale = max(d for row in terms for _, d in row)
    totals = [0] * count
    for index, row in zip(inverse, terms, strict=True):
        totals[index] += sum(v * (scale // d) for v, d in row)
    return totals, scale * len(SEEDS)


def _percentile(ordered, numerator):
    index, remainder = divmod((len(ordered) - 1) * numerator, 40)
    a, b = ordered[index:index + 2]
    return float(((40 - remainder) * a + remainder * b) / 40)


def exact(roots, columns, seed, *, repeats=4096):
    """Average original signed scores, then interpolate paired topic means."""
    _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
    require(len(counts) >= 2 and repeats >= 2 and roots.ndim == 1 and columns
            and all(x.shape == (len(roots), 2 * len(SEEDS))
                    and x.dtype == np.float64 and np.isfinite(x).all()
                    for x in columns.values()), 'Signed gate inputs')
    sizes = counts.tolist()
    rows = {key: _totals(inv, len(sizes), x) for key, x in columns.items()}
    ratios = {key: [] for key in rows}
    rng = np.random.default_rng(seed)
    digest = sha256()
    for at in range(0, repeats, 128):
        shape = (min(repeats - at, 128), len(sizes))
        draws = rng.integers(len(sizes), size=shape, dtype=np.int32)
        digest.update(draws.astype('<i4', copy=False).tobytes())
        for draw in draws:
            idx = draw.tolist()
            n = sum(map(sizes.__getitem__, idx))
            for key, (sums, scale) in rows.items():
                total = sum(map(sums.__getitem__, idx))
                ratios[key].append(Fraction(total, n * scale))
    result = {}
    for key, (sums, scale) in rows.items():
        values = sorted(ratios[key])
        result[key] = dict(mean=float(Fraction(sum(sums), len(roots) * scale)),
                           interval=[_percentile(values, p) for p in (1, 39)])
    return result, digest.hexdigest()


def _refine(panel, mask, entry, depth):
    def get(name, j):
        return panel.ledgers[name].scores[mask, j]

    columns = {}
    for j, metric in enumerate(METRICS):
        both = [get(f'{s}-1-both', j) for s in SEEDS]
        frozen = [-get('frozen', j)] * len(SEEDS)
        columns['protected:both-frozen', metric] = np.column_stack(both + frozen)
        if depth and metric == 'ndcg10':
            blind = [-get(f'{s}-1-blind', j) for s in SEEDS]
            columns['protected:both-blind', metric] = np.column_stack(both + blind)
    corrected, pin = exact(panel.roots[mask], columns, entry['seed'])
    require(pin == entry['draws'], 'Gate draw mismatch')
    legacy = {}
    for (key, metric), values in corrected.items():
        original = entry['differences'][key][metric]
        legacy[key + '/' + metric] = {field: original[field] for field in values}
        original.update(values)
    return legacy


def precise_screen(depth, general, fit_roots):
    """Run validated historical diagnostics, then resolve all decision endpoints."""
    result = screen(depth, general, fit_roots)
    audit = {field: result[field] for field in ('checks', 'scale_screen', 'retention_sensitive')}
    labels, sizes = np.unique(general.roots, return_counts=True)
    outside = general.roots != labels[sizes.argmax()]
    roles = ('depth', 'general', 'without_largest')
    for role, panel, mask in zip(roles, (depth, general, general),
                                 (slice(None), slice(None), outside), strict=True):
        audit[role] = _refine(panel, mask, result[role], role == 'depth')
    result.update(decision(*(result[r]['differences'] for r in roles)))
    result['legacy_fp64_audit'] = audit
    return result
