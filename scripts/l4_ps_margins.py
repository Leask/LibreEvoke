"""Explain paired wins via the exact common/directional margin decomposition."""

import json
from pathlib import Path
import sys

import numpy as np

from l4_kp_eval import frozen
from l4_ps_eval import reload_head
from l4_ps_gate import ARMS, SEEDS, inputs, read
from l4_ps_judge import cohort, pair_stats, triplets
from l4_response_fit import enable
from l4_run import ROOT, check, save, verify


def margins(scores, rows):
    values = []
    for i, a, b, _ in triplets(rows):
        gap_a = scores[i, a, None] - scores[i, b]
        gap_b = scores[i + 1, a, None] - scores[i + 1, b]
        common = (gap_a + gap_b) * .5
        direction = (gap_a - gap_b) * .5
        right = direction > 0
        win = direction > np.abs(common)
        check(np.array_equal(win, (gap_a > 0) & (gap_b < 0)), 'Dual margin identity')
        values.append([right.mean(), (right & ~win).mean(), win.mean(),
                       (direction == 0).mean(), (direction ** 2).mean(), (common ** 2).mean()])
    return np.asarray(values)


def stats(values):
    right, blocked, won, tied, anti, common = values.mean(axis=0)
    return dict(strict=float(right), blocked=float(blocked), dual=float(won), tie=float(tied),
                directional_share=float(anti / (anti + common)) if anti + common else None)


def main(out, name, pin):
    sealed = verify(ROOT / 'runs' / name, pin)
    meta = json.loads((sealed.parent / 'exit.json').read_text())
    check(meta['stage'] == 'l4_ps_eval', 'Expected terminal readout')
    bank, bank_pin, heads, heads_pin, dense, dense_pin = meta['args']
    fit = verify(ROOT / 'runs' / heads, heads_pin)
    ref = verify(ROOT / 'runs' / dense, dense_pin)
    enable()
    docs, rows, q, d = cohort(bank, bank_pin, dev=True)
    scores, _, work = frozen(docs, rows, q, d)
    scores['dense'] = np.load(ref / 'dense.npy', allow_pickle=False).astype(float)
    info = {k: stats(margins(v, rows)) for k, v in scores.items()}
    for arm in ARMS:
        centroid = np.load(fit / 'template.npy', allow_pickle=False) if arm == 'T' else None
        tensors = inputs(q, d, centroid, 'cuda')
        expected = np.load(sealed / f'{arm}.npy', allow_pickle=False)
        total, residual = [], []
        for j, seed in enumerate(SEEDS):
            net = reload_head(fit, arm, seed)
            pred, _, _ = read(net, tensors, q, d, scores, work)
            check(np.array_equal(pair_stats(pred, rows), expected[j, :, 4:]), 'Replay')
            total.append(margins(pred, rows))
            residual.append(margins(pred - scores['F'], rows))
        info[arm] = stats(np.mean(total, axis=0))
        info[arm + '_change'] = stats(np.mean(residual, axis=0))
    save(out / 'summary.json', info)


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
