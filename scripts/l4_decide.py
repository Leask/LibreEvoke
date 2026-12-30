"""L4.14. Offline, fit-only admission test for conditional supervision."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import calibration, panel, routes
from l4_axis_eval import compiled
from l4_axis_fit import SEEDS, inputs, walk
from l4_judge import interval, logits, offline_logits
from l4_kp_eval import frozen
from l4_ps_encode import request
from l4_ps_judge import TASK, triplets
from l4_run import ROOT, check, save, sha, verify
from l4_score import array_digest
from l4_teacher8 import FILES, REV, validate

ROUTE = '5b0d83d094164f7aa6c17385670d065b99780cdf9e46e66a04eacf4f18de5281'
HEADS = '6f84b3acacdd46473827ae2d6f18b4ef739a90753cdd3a67f7c70730b76bc3e1'


def fit_heads():
    src = verify(ROOT / 'runs/j19', HEADS)
    info = json.loads((src / 'summary.json').read_text())
    check(info['calibration'] == ROUTE, 'Route mismatch')
    return src, info['heads']


def challengers(f, changes, judged, depth=10, limit=4):
    rank = lambda z: np.argsort(-z, kind='stable')[:depth].tolist()
    current = rank(f)
    keep = {j for j in current if j not in judged}
    items = set([j for j in current if j in keep][:limit])
    for change in changes:
        added = [j for j in rank(f + change) if j not in judged and j not in keep]
        items.update(added[:limit])
    return items


def slates(rows, base, changes):
    check(not any(r['dev'] for r in rows), 'Fit only')
    known, risk = [], []
    for i, _, _, ids in triplets(rows):
        known.extend((i, j) for j in ids)
        rivals = set()
        for k in (i, i + 1):
            rivals.update(challengers(base[k], changes[:, k], set(ids)))
        risk.extend((i, j) for j in sorted(rivals))
    return known, risk


def prompts(docs, rows, known, risk):
    tasks = []
    for i, j in known + risk:
        check(docs[j]['fit'] and not rows[i]['dev'], 'Unexpected split')
        queries = [rows[i + k]['query'] for k in range(2)]
        if j in rows[i + 2]['positive']:
            other = (i + 3) % len(rows)
            check(rows[i]['group'] != rows[other]['group']
                  and docs[j]['group'] == rows[i]['group'], 'Wrong contrast')
            queries += [request(k, '') for k in range(2)]
            queries += [rows[other + k]['query'] for k in range(2)]
        tasks.extend((text, docs[j]['text']) for text in queries)
    check(len(tasks) == 6 * len(known) + 2 * len(risk), 'Slate')
    return tasks


def statistics(v, rows):
    """v = [F+, F-, small(+,-) x 3, big(+,-) x 3] on marked rows."""
    gains = []
    for i, a, b, _ in triplets(rows):
        z = v[i // 3, a, None] - v[i // 3, b]
        sides = z.reshape(*z.shape[:2], -1, 2)
        one = sides[..., 0] - sides[..., 1]
        success = .5 + .5 * np.sign(one)
        orig = np.stack([z[..., 0], -z[..., 1]], -1)
        target = one[..., -3, None]
        rescue = (orig < 0) & (target > 0)
        harm = (orig > 0) & (target < 0)
        gains.append([*success.mean((0, 1)), rescue.mean(), harm.mean(),
                      (orig == 0).mean(), (target == 0).mean()])
    rates = np.array(gains)
    check(np.isfinite(rates).all(), 'Missing judge')
    names = ('F', 'small', 'small_blank', 'small_rotate', 'big', 'blank', 'rotate',
             'repair', 'damage', 'base_tie', 'teacher_tie')
    diffs = {names[k]: interval(rates[:, 4] - rates[:, k]) for k in (0, 1, 5, 6)}
    allowed = all(diffs[k][1] > 0 for k in ('F', 'blank', 'rotate')) and diffs['small'][0] > 0
    return dict(rates=dict(zip(names, rates.mean(0).tolist(), strict=True)), gains=diffs,
                admitted=bool(allowed), repair_net=interval(rates[:, 7] - rates[:, 8]))


def supply():
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    idf, unit = calibration('j18', ROUTE)
    x, y, sign, _, work = routes(q, d, rows, idf)
    src, records = fit_heads()
    changes = []
    tensors = inputs(q, d, x, y, sign, None, 'cuda')
    for seed in SEEDS:
        u, c = compiled(src, 'H', seed, tensors)
        check(array_digest(u, c) == records[f'H{seed}']['signature'], 'Head drift')
        changes.append(walk(x, y, u, c, unit, work))
    known, risk = slates(rows, base, np.stack(changes))
    check(len(rows) == 141 and len(known) == 381 and risk, 'Panel drift')
    return docs, rows, base, known, risk


def main(out, name, pin):
    folder = verify(ROOT / 'runs' / name, pin)
    check(set(p.name for p in folder.iterdir()) == set(FILES) and
          sha(folder.parent / 'src/l4_teacher8.py') == sha(Path(__file__).with_name('l4_teacher8.py')),
          'Snapshot mismatch')
    manifest = json.loads((folder.parent / 'exit.json').read_text())['artifacts']
    for k, (size, ref) in FILES.items():
        if len(ref) == 64:
            check(manifest[k] == ref, 'Weights')
        else:
            validate(folder / k, size, ref)
    docs, rows, base, known, risk = supply()
    tasks = prompts(docs, rows, known, risk)
    n = len(known)
    print('calls', n * 6, len(tasks))
    small, meta = logits(tasks[:n * 6], instruction=TASK)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    large, info = offline_logits(tasks, TASK, folder, 16)
    v = np.full((len(rows) // 3, len(docs), 14), np.nan)
    raw = np.full_like(base, np.nan)
    for (i, j), a, b in zip(known, small.reshape(-1, 6),
                            large[:n * 6].reshape(-1, 6), strict=True):
        v[i // 3, j] = np.r_[base[i:i + 2, j], a, b]
        raw[i:i + 2, j] = b[:2]
    for (i, j), scores in zip(risk, large[n * 6:].reshape(-1, 2), strict=True):
        raw[i:i + 2, j] = scores
    result = statistics(v, rows)
    if result['admitted']:
        np.save(out / 'scores.npy', raw, allow_pickle=False)
    save(out / 'summary.json', dict(result, revision=REV, snapshot=pin, small=meta, big=info,
                                    known=n, risk=len(risk), calls=len(tasks) + n * 6,
                                    base=array_digest(base)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
