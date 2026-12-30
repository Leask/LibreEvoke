"""Terminal full-corpus readout and post-hoc interference accounting."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import WIDTH, calibration, ceiling, links, panel, routes
from l4_axis_fit import ARMS, SEEDS, compile_codes, inputs, mean_context, network, posting, walk
from l4_kp_eval import frozen, measure
from l4_ps_eval import COLUMNS, measures, report
from l4_ps_margins import margins, stats as margin_stats
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import LEX, array_digest, stats

REFERENCE = '696c36af4d90d4d4a5aa188fb129ce0248dc81f04e7c624d058a4b49bb70ec3f'
PREVIOUS = '6f218695287da019ba1f8f6bc8a55d1cfb98b1bfff73be5560a76363433f9464'


def overlap(main, route):
    offset = WIDTH * np.arange(len(main['keys']))[:, None]
    flat = (main['keys'] + offset).ravel()
    ids = route['keys'] + offset
    j = np.minimum(np.searchsorted(flat, ids), len(flat) - 1)
    return (flat[j] == ids) & (main['weights'].ravel()[j] > 0)


def interference(base, changed, rows):
    # Swap only the scores for judged (J) or unjudged (U) items. Keep all competitors.
    marked = np.zeros_like(base, dtype=bool)
    for i, row in enumerate(rows):
        marked[i, row['positive'] + row['negative']] = True

    def metrics(matrix):
        return measure(matrix, rows).reshape(-1, 3, 3)[:, :2, :2].mean(1)

    a, b = metrics(base), metrics(changed)
    j = metrics(np.where(marked, changed, base))
    u = metrics(np.where(marked, base, changed))
    return np.column_stack(((j - a + b - u) * .5, (u - a + b - j) * .5))


def turnover(base, changed, rows):
    delta = []
    for r, a, b in zip(rows, base, changed, strict=True):
        if r['side'] == 2:
            continue
        pos = r['positive']
        before, after = [np.argsort(-s, kind='stable').argsort()[pos] for s in (a, b)]
        delta.append([np.sum((before >= k) & (after < k)) for k in [10, 100]]
                     + [np.sum((before < k) & (after >= k)) for k in [10, 100]])
    return np.sum(delta, axis=0)


def controls(x, y, u, c, unit, work, seed, keep_q, keep_d, delta, sae):
    rng = np.random.default_rng(seed)
    flip = rng.choice(np.array([-1, 1], dtype=np.int8), size=c.shape)
    return dict(R=walk(x, y, u, c * flip, unit, work),
                A=walk(x, y, np.abs(u), np.abs(c), unit, work),
                O=walk(x, y, u * keep_q, c * keep_d, unit, work),
                C=np.clip(delta, -.20 * sae, .20 * sae))


def compiled(folder, arm, seed, tensors):
    net = network(seed, 'cuda')
    with np.load(folder / f'{arm}{seed}.npz', allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return compile_codes(net.eval(), tensors)


def replay(folder, info, centroid, idf):
    _, rows, q, d = panel(False)
    x, y, signs, _, _ = routes(q, d, rows, idf)
    check(np.array_equal(centroid, mean_context(q)), 'Template changed')
    for arm in ARMS:
        tensors = inputs(q, d, x, y, signs, centroid if arm == 'T' else None, 'cuda')
        for seed in SEEDS:
            u, c = compiled(folder, arm, seed, tensors)
            check(array_digest(u, c) == info['heads'][f'{arm}{seed}']['signature'],
                  'Compiled fit codes drifted')


def summarize(values):
    data = report(values)
    lift = data['lift']
    data['gate'].update(
        over_frozen=lift['F']['d10'][1] > 0,
        over_controls=all(lift[k]['d10'][0] > 0 for k in ('R', 'A')),
        over_flip_dual=lift['X']['dual'][0] > 0)
    data['passed'] = all(data['gate'].values())
    return data


def main(out, name, pin, train, proof):
    enable()
    idf, unit = calibration(name, pin)
    folder = verify(ROOT / 'runs' / train, proof)
    info = json.loads((folder / 'summary.json').read_text())
    check(info['calibration'] == pin, 'Unbound calibration')
    for f in (folder.parent / 'src').iterdir():
        check(sha(f) == sha(Path(__file__).with_name(f.name)), 'Source drift')
    centroid = np.load(folder / 'template.npy', allow_pickle=False)
    replay(folder, info, centroid, idf)
    docs, rows, q, d = panel(True)
    scores, wl, ws = frozen(docs, rows, q, d)
    ref = verify(ROOT / 'runs/j12', REFERENCE)
    old = verify(ROOT / 'runs/j14', PREVIOUS)
    scores['dense'] = np.load(ref / 'dense.npy', allow_pickle=False)
    scores['dense_bm25'] = scores['dense'] + LEX * scores['bm25']
    values = {k: measures(v, rows) for k, v in scores.items()}
    with np.load(old / 'families.npz', allow_pickle=False) as prev:
        for k, v in values.items():
            check(np.array_equal(prev[k], v), 'Changed frozen reference')
        values['oldH'] = prev['H']
    base = scores['F']
    x, y, signs, counts, work = routes(q, d, rows, idf)
    keep_q, keep_d = overlap(q, x), overlap(d, y)
    neutral = signs == 0
    check(np.count_nonzero(neutral) == 32 and not work[neutral].any(), 'Routing')
    reps, decomposition, costs = defaultdict(list), [], {}
    turns, diffs, n_outside = [], [], []
    for arm in ARMS:
        tensors = inputs(q, d, x, y, signs, centroid if arm == 'T' else None, 'cuda')
        for seed in SEEDS:
            u, c = compiled(folder, arm, seed, tensors)
            delta = walk(x, y, u, c, unit, work)
            interventions = {arm: delta}
            if arm == 'H':
                interventions.update(controls(x, y, u, c, unit, work, seed, keep_q, keep_d,
                                              delta, scores['sae']))
                decomposition.append(interference(base, base + delta, rows))
                turns.append(turnover(base, base + delta, rows))
                diffs.append(margins(base + delta, rows))
                n_outside.append(int((abs(delta) > .20 * scores['sae']).sum()))
                idx = posting(y, c)
                costs = dict(index_bytes=sum(a.nbytes for a in idx), postings=len(idx[-1]),
                             original=stats(wl + ws), total=stats(wl + ws + work),
                             directional_extra=stats(work[~neutral]), extra=stats(work))
            for key, change in interventions.items():
                pred = base + change
                check(pred[neutral].tobytes() == base[neutral].tobytes(), 'Neutral changed')
                check(np.all(abs(change) <= counts * unit + 1e-12), 'Outside additive envelope')
                reps[key].append(measures(pred, rows))
            print(arm, seed)
    seeds = {}
    for k, mats in reps.items():
        seeds[k] = np.mean(mats, axis=1).tolist()
        values[k] = np.mean(mats, axis=0)
    result = summarize(values)
    prior = ceiling(scores, rows, .20 * scores['sae'])
    check(abs(prior['all']['r100'] - .900967261904762) < 1e-12, 'Old bound')
    new = ceiling(scores, rows, counts * unit)
    np.savez(out / 'families.npz', **values)
    np.savez(out / 'seeds.npz', **reps)
    np.save(out / 'attribution.npy', decomposition, allow_pickle=False)
    save(out / 'summary.json', dict(result, costs=costs, movement=np.mean(turns, 0).tolist(),
                                    contributions=np.mean(decomposition, axis=(0, 1)).tolist(),
                                    margins=margin_stats(np.mean(diffs, axis=0)),
                                    outside=n_outside, old=prior, new=new, seeds=seeds,
                                    coverage=float((links(counts, rows) > 0).mean()),
                                    columns=COLUMNS, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
