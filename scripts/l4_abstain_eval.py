"""One terminal readout for L4.14 with no teacher inputs at retrieval."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_abstain import backbone, compile_gate, gate, read
from l4_axis import WIDTH, calibration, panel, routes
from l4_axis_eval import REFERENCE, interference, turnover
from l4_axis_fit import SEEDS, mean_context
from l4_decide import HEADS, ROUTE, fit_heads
from l4_judge import interval
from l4_kp_eval import frozen
from l4_ps_eval import COLUMNS, measures
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import array_digest, stats

OLD = '4427bb264ba10db55ab47caa4ec2ac408767ce4e5e07d264ab12b8d711e7a92e'


def actions(rows, base, ceiling, delta):
    """Counts per query-positive, not one vote per easy pair."""
    counts = defaultdict(int)
    for row, old, cap, change in zip(rows, base, ceiling, delta, strict=True):
        if row['side'] == 2:
            continue
        pos, neg = row['positive'], row['negative']
        first = old[neg].max()
        final = (old + change)[neg].max()
        for j in pos:
            wrong = old[j] <= first
            label = 'repair' if wrong else 'keep'
            counts[label] += 1
            counts[label + '_active'] += int(change[j] > 0)
            counts[label + '_correct'] += int(old[j] + change[j] > final)
            if wrong:
                counts['has_key'] += int(cap[j] > 0)
                counts['reachable'] += int(old[j] + cap[j] > first)
        for k in (10, 100):
            a, b = [set(np.argsort(-v, kind='stable')[:k]) for v in (old, old + change)]
            counts[f'unknown{k}'] += len((b - a) - set(pos) - set(neg))
    return counts


def comparison(values, main):
    lift = {}
    for k, mat in values.items():
        diff = values[main] - mat
        lift[k] = {c: interval(v) for c, v in zip(COLUMNS, diff.T, strict=True)}
    f = lift['F']
    passed = dict(sham=lift['P']['d10'][1] > 0,
                  ranking=all(lift[k]['d10'][0] > 0 for k in ('F', 'T')),
                  teacher=main == 'E' and lift['W']['d10'][0] > 0,
                  direction=f['dual'][0] > 0 and f['wrong'][0] <= 0,
                  protection=f['r100'][1] >= -.002)
    return dict(lift=lift, gates=passed, passed=all(passed.values()),
                rates={k: v.mean(0).tolist() for k, v in values.items()}, columns=COLUMNS)


def load_student(folder, key, seed):
    net = gate(seed, 'cuda')
    with np.load(folder / f'{key}.npz', allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


def evaluate(folder, info, fit):
    docs, rows, q, d = panel(not fit)
    base, wl, ws = frozen(docs, rows, q, d)
    f = base['F']
    idf, unit = calibration('j18', ROUTE)
    src, records = fit_heads()
    x, y, signs, _, work = routes(q, d, rows, idf)
    centroid = np.load(src / 'template.npy', allow_pickle=False)
    if fit:
        check(np.array_equal(centroid, mean_context(q)), 'Template drift')
    data = q, d, x, y, signs, centroid
    reps, turns, counts, decomposition = [defaultdict(list) for _ in range(4)]
    costs = []
    main = info['arms'][0]
    for arm in info['arms']:
        for seed in SEEDS:
            key = f'{arm}{seed}'
            feats, original, u, c = backbone(src, records, seed, data, arm == 'T', fit)
            net = load_student(folder, key, seed)
            gated = compile_gate(net, feats, original)
            if fit:
                check(array_digest(*gated) == info['heads'][key]['signature'], 'Reload')
            delta, visits, size = read(x, y, *gated, unit)
            full, _, _ = read(x, y, u, c, unit)
            check(np.all(visits <= work) and (delta >= 0).all()
                  and np.all(delta <= full + 1e-12), 'Nonnegative subindex')
            changes = {arm: delta}
            if arm == main:
                ratio = float(delta.sum() / full.sum())
                changes.update(G=full, K=full * ratio)
                costs.append(dict(ratio=ratio, size=size, index_bytes=5 * size + 4 * (2 * WIDTH + 1),
                                  extra=stats(visits[signs != 0]), total=stats(wl + ws + visits),
                                  changed=int(np.count_nonzero(delta))))
            for name, change in changes.items():
                pred = f + change
                check(pred[signs == 0].tobytes() == f[signs == 0].tobytes(), 'Both changed')
                reps[name].append(measures(pred, rows))
                counts[name].append(actions(rows, f, full, change))
                turns[name].append(turnover(f, pred, rows))
                decomposition[name].append(interference(f, pred, rows))
            print('replay' if fit else 'terminal', key)
    values = {k: np.mean(v, axis=0) for k, v in reps.items()}
    values['F'] = measures(f, rows)
    if not fit:
        ref = verify(ROOT / 'runs/j12', REFERENCE)
        old = verify(ROOT / 'runs/j20', OLD)
        values['dense'] = measures(np.load(ref / 'dense.npy', allow_pickle=False), rows)
        with np.load(old / 'families.npz', allow_pickle=False) as held:
            for k in ('F', 'dense'):
                check(np.array_equal(values[k], held[k]), 'Frozen panel drift')
            values['H'] = held['H']
    result = comparison(values, main)
    result.update(actions=counts, costs=costs, base_work=stats(wl + ws),
                  movement={k: np.mean(v, 0).tolist() for k, v in turns.items()},
                  contributions={k: np.mean(v, (0, 1)).tolist() for k, v in decomposition.items()},
                  seeds={k: np.mean(v, 1).tolist() for k, v in reps.items()})
    return result, values


def main(out, name, pin):
    enable()
    folder = verify(ROOT / 'runs' / name, pin)
    for p in (folder.parent / 'src').iterdir():
        check(sha(p) == sha(Path(__file__).with_name(p.name)), 'Source drift')
    info = json.loads((folder / 'summary.json').read_text())
    check(info['origin'] == HEADS and info['arms'] in (list('EWPT'), list('WPT')),
          'Unexpected training')
    for split, fit in [('fit', True), ('dev', False)]:
        data, values = evaluate(folder, info, fit)
        save(out / f'{split}.json', data)
        np.savez(out / f'{split}.npz', **values)
    save(out / 'summary.json', dict(origin=pin, main=info['arms'][0], gates=data['gates'],
                                    passed=data['passed'], peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
