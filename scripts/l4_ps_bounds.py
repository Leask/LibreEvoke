"""Exposed-panel diagnostics only. No fitting or selection from these oracles."""

import json
from pathlib import Path
import sys

import numpy as np

from l4_judge import interval
from l4_kp_eval import frozen, measure
from l4_ps_eval import reload_head
from l4_ps_gate import ARMS, SEEDS, inputs, read
from l4_ps_judge import cohort, pair_stats, triplets
from l4_response_fit import enable
from l4_run import ROOT, check, save, verify


def extreme(scores, rows, all_unknown):
    # Relax the factorization: allow an independent signed change for every match.
    base, step = scores['F'], .2 * scores['sae']
    out = base.copy()
    for i, row in enumerate(rows):
        if row['side'] == 2:
            continue
        if all_unknown:
            out[i] -= step[i]
        else:
            out[i, row['negative']] -= step[i, row['negative']]
        out[i, row['positive']] = (base[i] + step[i])[row['positive']]
    rates = measure(out, rows).reshape(-1, 3, 3)[:, :2].mean(axis=(0, 1))
    return dict(d10=float(rates[0]), r100=float(rates[1]),
                dual=float(pair_stats(out, rows)[:, 1].mean()))


def separation(scores, rows):
    # Remove common popularity: can score A minus score B order A vs B documents?
    diff = np.zeros_like(scores)
    delta = []
    for i, _, _, ids in triplets(rows):
        a, b, both = scores[i:i + 3, ids]
        diff[i, ids], diff[i + 1, ids] = a - b, b - a
        delta.append([np.mean(((a - b) / 2) ** 2), np.mean(((a + b) / 2) ** 2),
                      np.mean(both ** 2)])
    return np.column_stack((pair_stats(diff, rows)[:, 0], delta))


def diagnose(which, bank, fit, dense, sealed):
    docs, rows, q, d = cohort(*bank, dev=which == 'dev')
    scores, _, work = frozen(docs, rows, q, d)
    if which == 'dev':
        scores['dense'] = dense
    base = scores['F']
    denom = .2 * scores['sae']
    measured = [denom[i:i + 3, ids].flatten() for i, _, _, ids in triplets(rows)]
    notes = dict(no_link=int(np.sum(np.concatenate(measured) == 0)))
    for k in ('F', 'sae', 'dense'):
        if k in scores:
            notes[k] = separation(scores[k], rows)[:, 0].mean().item()
    notes['free_judged'] = extreme(scores, rows, False)
    notes['free_all'] = extreme(scores, rows, True)
    data = {}
    for arm in ARMS:
        centroid = np.load(fit / 'template.npy', allow_pickle=False) if arm == 'T' else None
        tensors = inputs(q, d, centroid, 'cuda')
        runs = []
        for j, seed in enumerate(SEEDS):
            net = reload_head(fit, arm, seed)
            pred, _, _ = read(net, tensors, q, d, scores, work)
            if which == 'dev':
                expected = np.load(sealed / f'{arm}.npy', allow_pickle=False)[j]
                check(np.array_equal(pair_stats(pred, rows), expected[:, 4:]), 'Changed model')
            change = np.divide(pred - base, denom, out=np.zeros_like(base), where=denom > 0)
            check(np.max(abs(change)) <= 1. + 1e-10, 'Envelope exceeded')
            runs.append(separation(change, rows))
        data[arm] = np.mean(runs, axis=0)
        auc, anti, common, neutral = data[arm].mean(0)
        notes[arm] = dict(auc=float(auc), anti_fraction=float(anti / (common + anti)),
                          neutral_rms=float(np.sqrt(neutral)))
    for k in ('X', 'T'):
        notes['H-' + k] = interval(data['H'][:, 0] - data[k][:, 0])
    return notes


def main(out, name, pin, fit_name, fit_pin, ref_name, ref_pin, eval_name, eval_pin):
    enable()
    fit, ref, sealed = [verify(ROOT / 'runs' / n, h) for n, h in
                        [(fit_name, fit_pin), (ref_name, ref_pin), (eval_name, eval_pin)]]
    check(json.loads((fit / 'summary.json').read_text())['bank'] == pin, 'Bank')
    check(json.loads((sealed.parent / 'exit.json').read_text())['args'] ==
          [name, pin, fit_name, fit_pin, ref_name, ref_pin], 'Panel mismatch')
    dense = np.load(ref / 'dense.npy', allow_pickle=False)
    save(out / 'summary.json', {k: diagnose(k, (name, pin), fit, dense, sealed)
                                for k in ('fit', 'dev')})


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
