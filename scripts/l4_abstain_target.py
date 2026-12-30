"""Post-hoc fit-only target feasibility. No optimization, routing or dev query."""

from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from l4_abstain import need, teaching
from l4_axis import calibration, panel
from l4_decide import ROUTE
from l4_judge import interval
from l4_kp_eval import frozen
from l4_run import check, save


def audit(rows, base, unit, teacher):
    """Even with no collateral changes, can the exact target clear the gap?"""
    records, within = [], []
    check(not any(r['dev'] for r in rows), 'Fit only')
    for i, row in enumerate(rows):
        if i % 3 == 2:
            continue
        pos, neg = row['positive'], row['negative']
        a = teacher[i, pos]
        b = teacher[i + 1 - 2 * (i % 3), pos]
        raw = need(row, base[i], unit)
        gap = (base[i, neg].max() - base[i, pos]) / unit
        rel, absolute = expit(a - b), expit(a)
        strength = rel * absolute
        mask = gap >= 0
        if mask.any() and (~mask).any():
            diff = strength[mask, None] - strength[~mask]
            within.append((i // 3, float(.5 + .5 * np.sign(diff).mean())))
        for j in np.flatnonzero(mask):
            records.append((gap[j], raw[j], rel[j], absolute[j]))
    g, target, r, a = np.asarray(records).T
    check(np.isfinite([g, target, r, a]).all(), 'Bad teacher targets')
    thresholds = {'human': target, 'relative': target * r, 'absolute': target * a,
                  'combined': target * r * a}
    flips = {k: int((v > g).sum()) for k, v in thresholds.items()}
    groups = sorted({i for i, _ in within})
    auc = [np.mean([v for i, v in within if i == group]) for group in groups]
    return dict(cases=len(g), gap_in_units=np.quantile(g, [.1, .5, .9]).tolist(),
                flips=flips, support_not_assumed=True, mixed_queries=len(within),
                mixed_groups=len(groups), within_auc=interval(auc) if auc else None)


def main(out, name, pin):
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    _, unit = calibration('j18', ROUTE)
    result = audit(rows, base, unit, teaching(name, pin, base))
    save(out / 'summary.json', dict(result, teacher=pin, unit=unit))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
