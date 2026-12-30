"""One terminal new-frame readout. No fitting, query-conditioned index or oracle."""

from pathlib import Path
import sys

import numpy as np

from l4_abstain import backbone
from l4_axis import calibration, panel
from l4_axis_fit import SEEDS
from l4_choice import ARMS, DOCS, choose, dictionary, features, restore, scores
from l4_decide import ROUTE, fit_heads
from l4_joint import evaluate, view
from l4_judge import interval
from l4_ps_eval import measures
from l4_repair import inputs, verified
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest


def losses(rows, before, after):
    lost = 0
    for i, row in enumerate(rows):
        if i % 3 == 2:
            continue
        pos, neg = row['positive'], row['negative']
        won = before[i, pos, None] > before[i, neg]
        lost += int((won & (after[i, pos, None] <= after[i, neg])).sum())
    return lost


def replay(path, meta, atoms, d, y, idf, c, seed):
    values = inputs(d, y, idf, c, 'E')
    gate = restore(path, f'gate{seed}', values.shape[-1], seed)
    doc = scores(gate, values, c, True)
    mask = doc >= meta['cut']
    check(mask.sum() == DOCS, 'Budget drift')
    codes = {}
    for arm in ARMS:
        key = f'{arm}{seed}'
        batch = features(values, atoms, y['keys'], seed, arm)
        net = restore(path, key, batch.shape[-1], seed)
        code = choose(c, scores(net, batch, c), mask)
        check(array_digest(code) == meta['heads'][arm]['signature'], 'Signature')
        with np.load(path / f'read{key}.npz', allow_pickle=False) as z:
            check(np.array_equal(code, z['code']), 'Changed index')
        codes[arm] = code
    return codes


def summarize(values, results):
    # One observation per claim, not per seed or per wording.
    mean = {k: np.mean(v, 0) for k, v in values.items()}
    diff = {k: interval(mean['J'][:, 0] - v[:, 0]) for k, v in mean.items() if k != 'J'}
    recall = interval(mean['J'][:, 1] - mean['F'][:, 1])
    gate = (all(diff[k][1] > 0 for k in 'IAP') and diff['F'][0] > 0
            and recall[0] >= 0 and all(r['J']['pair_loss'] == 0 for r in results.values()))
    return dict(d10=diff, r100=recall, admitted=bool(gate),
                means={k: v.mean(0).tolist() for k, v in mean.items()})


def main(out, name, pin, frame, digest):
    enable()
    path, info = verified(name, pin)
    src, origin = verified(*info['source'])
    idf, unit = calibration('j18', ROUTE)
    check(unit == origin['unit'], 'Budget drift')
    docs, old, q, d = panel(False)
    atoms, codes = dictionary(), {}
    y = view(docs, d, old, q, idf)[2][3]
    for seed in SEEDS:
        with np.load(src / f'{seed}.npz', allow_pickle=False) as z:
            codes[seed] = replay(path, info['results'][str(seed)], atoms, d, y, idf, z['c'], seed)
    rows, base, data = view(docs, d, old, q, idf, (frame, digest), 'C')
    results, metrics = {}, {k: [] for k in ARMS}
    metrics['F'] = [measures(base, rows)]
    heads, refs = fit_heads()
    for seed in SEEDS:
        _, _, u, c = backbone(heads, refs, seed, data, False, False)
        with np.load(src / f'{seed}.npz', allow_pickle=False) as z:
            check(np.array_equal(z['c'], c), 'Backbone drift')
        group = {}
        for arm, code in codes[seed].items():
            rec, values, _, delta = evaluate(rows, base, unit, data[2], y, u, code)
            rec['pair_loss'] = losses(rows, base, base + delta * unit)
            metrics[arm].append(values)
            group[arm] = rec
        results[str(seed)] = group
    np.savez(out / 'metrics.npz', **{k: np.stack(v) for k, v in metrics.items()})
    save(out / 'summary.json', dict(results=results, source=[name, pin], view=[frame, digest],
                                    **summarize(metrics, results)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
