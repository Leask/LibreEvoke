"""Reopen fixed heads and score every perspective before consulting held labels."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_judge import interval
from l4_kp_eval import frozen, measure
from l4_ps_gate import ARMS, SEEDS, inputs, model, read, templates
from l4_ps_judge import cohort, pair_stats
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import LEX, array_digest, stats

COLUMNS = ('d10', 'r100', 'both10', 'both100', 'accuracy', 'dual', 'wrong')


def measures(scores, rows):
    rank = measure(scores, rows).reshape(-1, 3, 3)
    return np.column_stack((rank[:, :2, :2].mean(1), rank[:, 2, :2], pair_stats(scores, rows)))


def report(values):
    check(all(a.shape == values['F'].shape and np.isfinite(a).all() for a in values.values()),
          'Metric coverage')
    rates = {k: dict(zip(COLUMNS, a.mean(0).tolist(), strict=True)) for k, a in values.items()}
    lift, wins = {}, {}
    for arm, a in values.items():
        if arm == 'H':
            continue
        diff = values['H'] - a
        lift[arm] = {k: interval(x) for k, x in zip(COLUMNS, diff.T, strict=True)}
        wins[arm] = [int(op(diff[:, 0], 1e-12 * sign).sum())
                     for op, sign in [(np.greater, 1), (np.less, -1)]]
    gate = dict(primary=lift['X']['d10'][1] > 0,
                ranking=all(lift[k]['d10'][0] > 0 for k in ('F', 'sae', 'T')),
                reversal=all(lift[k]['dual'][0] > 0 for k in ('F', 'T')),
                protection=all(lift['F'][k][1] >= -.002 for k in ('r100', 'both10', 'both100')))
    return dict(rates=rates, lift=lift, wins=wins, gate=gate, passed=all(gate.values()))


def reload_head(path, arm, seed):
    net = model(seed, 'cuda')
    with np.load(path / f'{arm}{seed}.npz', allow_pickle=False) as raw:
        net.load_state_dict({k: torch.from_numpy(raw[k]) for k in raw.files})
    return net.eval()


def replay(path, info, centroid, name, pin):
    docs, rows, q, d = cohort(name, pin)
    scores, _, work = frozen(docs, rows, q, d)
    check(np.array_equal(centroid, templates(q)), 'Template drift')
    for arm in ARMS:
        tensors = inputs(q, d, centroid if arm == 'T' else None, 'cuda')
        for seed in SEEDS:
            net = reload_head(path, arm, seed)
            _, u, c = read(net, tensors, q, d, scores, work)
            check(array_digest(u, c) == info['heads'][f'{arm}{seed}']['gates'], 'Reload drift')


def main(out, name, pin, fit_name, fit_pin, ref_name, ref_pin):
    enable()
    fit = verify(ROOT / 'runs' / fit_name, fit_pin)
    ref = verify(ROOT / 'runs' / ref_name, ref_pin)
    for folder, script in ((fit, 'l4_ps_fit'), (ref, 'l4_ps_dense')):
        check(json.loads((folder.parent / 'exit.json').read_text())['stage'] == script,
              'Unexpected stage')
        for f in (folder.parent / 'src').iterdir():
            check(sha(f) == sha(Path(__file__).with_name(f.name)), 'Source drift')
    info = json.loads((fit / 'summary.json').read_text())
    check(info['bank'] == pin, 'Wrong bank')
    centroid = np.load(fit / 'template.npy', allow_pickle=False)
    replay(fit, info, centroid, name, pin)

    docs, rows, q, d = cohort(name, pin, dev=True)
    scores, lexical, semantic = frozen(docs, rows, q, d)
    scores['dense'] = np.load(ref / 'dense.npy', allow_pickle=False)
    scores['dense_bm25'] = scores['dense'] + LEX * scores['bm25']
    values = {k: measures(a, rows) for k, a in scores.items()}
    seeds = {}
    for arm in ARMS:
        tensors = inputs(q, d, centroid if arm == 'T' else None, 'cuda')
        reps = []
        for seed in SEEDS:
            net = reload_head(fit, arm, seed)
            prediction, u, c = read(net, tensors, q, d, scores, semantic)
            check(np.isfinite(prediction).all(), 'Invalid student')
            reps.append(measures(prediction, rows))
            seeds[f'{arm}{seed}'] = reps[-1].mean(0).tolist()
        np.save(out / f'{arm}.npy', np.stack(reps), allow_pickle=False)
        values[arm] = np.mean(reps, axis=0)
        print('read', arm)
    check(values['F'].shape == (32, len(COLUMNS)), 'Not the held families')
    np.savez(out / 'families.npz', **values)
    save(out / 'summary.json', dict(report(values), seeds=seeds, columns=COLUMNS,
                                    visits=stats(semantic + lexical), semantic=stats(semantic),
                                    extra_bytes=int(np.count_nonzero(d['weights'])),
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
