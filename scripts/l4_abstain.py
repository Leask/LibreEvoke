"""L4.14: train independent abstention gates on frozen polarity postings."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
from torch import nn

from l4_axis import WIDTH, calibration, panel, routes
from l4_axis_eval import compiled
from l4_axis_fit import SEEDS, inputs, mean_context, walk
from l4_decide import HEADS, ROUTE, fit_heads, slates
from l4_kp_eval import frozen
from l4_ps_eval import measures
from l4_response import blocks, judge_links
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import array_digest, traverse


def need(row, base, unit):
    margin = base[row['positive']] - base[row['negative']].max()
    return np.where(margin > 0, 0., np.minimum(1., .25 - margin / unit))


def labels(rows, base, unit, risk, teacher, arm, seed):
    check(not any(r['dev'] for r in rows), 'Fit labels only')
    check(arm in ('W', 'P', 'T', 'E') and (arm != 'E' or teacher is not None),
          'No teacher')
    schedule = []
    rng = np.random.default_rng(seed)
    live = teacher is not None and arm != 'W'
    for i, row in enumerate(rows):
        if i % 3 == 2:
            continue
        pos, neg = row['positive'], row['negative']
        rivals = [j for k, j in risk if k == i - i % 3]
        ids = pos + neg + rivals
        n = len(pos) + len(neg)
        check(rivals and len(set(ids)) == len(ids), 'Duplicate or empty risk set')
        target = np.zeros(len(ids))
        target[:len(pos)] = need(row, base[i], unit)
        if teacher is None and arm == 'P':
            rng.shuffle(target[:n])
        weight = np.r_[np.full(n, .5 / n), np.full(len(rivals), .5 / len(rivals))]
        role = np.where(np.arange(len(ids)) >= n, 2, (target > 0).astype(int))
        advice = np.ones(len(ids))
        if live:
            a, b = teacher[i, ids], teacher[i + 1 - 2 * (i % 3), ids]
            check(np.isfinite([a, b]).all(), 'Teacher coverage')
            advice[:n] = expit(a[:n]) * expit(a[:n] - b[:n])
            advice[n:] = expit(-a[n:]) * expit(-b[n:])
        schedule.extend(zip([i] * len(ids), ids, role, target, weight, advice, strict=True))
    qi, di, group, target, weight, advice = map(np.asarray, zip(*schedule))
    if live and arm == 'P':
        for k in (1, 2):
            advice[group == k] = rng.permutation(advice[group == k])
    target *= advice
    weight[group == 2] *= advice[group == 2]
    return qi, di, target, weight / (len(rows) // 3 * 2)


def alignment(rows, x, y, qi, di):
    items = [dict(positive=di[qi == i].tolist(), negative=[]) for i in range(len(rows))]
    u, v, slots, scale = judge_links(items, x, y)
    check(np.array_equal(u, qi) and np.array_equal(v, di), 'Gather order')
    return slots, scale


def gate(seed, device):
    torch.manual_seed(seed)

    def head():
        net = nn.Sequential(nn.Linear(256, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(net[2].weight)
        nn.init.zeros_(net[2].bias)
        return net

    return nn.ModuleList([head(), head()]).to(device)


def encoded_gate(model, features, original):
    q, d = [(.5 + blocks(head, f).squeeze(-1)).clamp(0., 1.)
            for head, f in zip(model, features[:2], strict=True)]
    u = original[0] * q
    v = original[1] * d
    return u, v.round().detach() + (v - v.detach())


@torch.no_grad()
def compile_gate(model, features, original):
    u, v = encoded_gate(model, features, original)
    check(torch.isfinite(u).all() and torch.isfinite(v).all(), 'Nonfinite gates')
    return u.cpu().numpy(), v.cpu().numpy().astype(np.int8)


def split(route, code):
    check(code.shape == route['keys'].shape and not code[route['weights'] == 0].any(),
          'Route violation')
    i, j = np.nonzero(code)
    keys = route['keys'][i, j].astype(np.int64) + WIDTH * (code[i, j] < 0)
    return sparse.csr_matrix((np.abs(code[i, j].astype(float)), (i, keys)),
                             shape=(len(code), 2 * WIDTH))


def read(x, y, u, c, unit):
    check(c.dtype == np.int8 and (c >= -127).all(), 'Document precision')
    index = split(y, c)
    score, visits = traverse(split(x, u), index)
    # One int32 document id and int8 per posting, plus a shared int32 pointer array.
    return score * (unit / 127.), visits, int(index.nnz)


def train(features, original, x, y, rows, targets, seed, steps=80):
    device = features[0].device
    model = gate(seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    qi, di, target, weight = targets
    slots, mask = alignment(rows, x, y, qi, di)
    ix, where, active, label, w = [torch.as_tensor(t, device=device)
                                   for t in (qi, slots, mask, target, weight)]
    same = original[0][ix] * original[1].flatten()[where] > 0
    valid = (active * same).double()
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        u, c = encoded_gate(model, features, original)
        impact = u[ix].double() * c.flatten()[where].double() * valid
        delta = impact.sum(1) / 127.
        loss = (w * (delta - label).square()).sum()
        if step in (0, steps):
            trace.append(float(loss.detach()))
        if step < steps:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return model, trace, delta.detach().cpu().numpy()


def backbone(src, records, seed, data, template, fit):
    q, d, x, y, signs, centroid = data
    tensors = inputs(q, d, x, y, signs, centroid if template else None, 'cuda')
    arm = 'T' if template else 'H'
    u, c = compiled(src, arm, seed, tensors)
    if fit:
        check(array_digest(u, c) == records[f'{arm}{seed}']['signature'], 'Frozen drift')
    original = tuple(torch.as_tensor(a, dtype=torch.float32, device='cuda') for a in (u, c))
    return tensors, original, u, c


def teaching(name, pin, base):
    src = verify(ROOT / 'runs' / name, pin)
    for p in (src.parent / 'src').iterdir():
        check(sha(p) == sha(Path(__file__).with_name(p.name)), 'Source drift')
    meta = json.loads((src / 'summary.json').read_text())
    check(meta['base'] == array_digest(base), 'Changed F')
    scores = src / 'scores.npy'
    check(scores.exists() == meta['admitted'], 'Invalid permission')
    return np.load(scores, allow_pickle=False) if meta['admitted'] else None


def main(out, name, pin, *, trainer=train):
    enable()
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    teacher = teaching(name, pin, base)
    src, records = fit_heads()
    idf, unit = calibration('j18', ROUTE)
    x, y, signs, _, work = routes(q, d, rows, idf)
    data = q, d, x, y, signs, mean_context(q)
    changes = []
    for seed in SEEDS:
        _, _, u, c = backbone(src, records, seed, data, False, True)
        changes.append(walk(x, y, u, c, unit, work))
    known, risk = slates(rows, base, np.stack(changes))
    check(len(known) == 381 and len(risk) == 722, 'Panel drift')
    arms = ('E', 'W', 'P', 'T') if teacher is not None else ('W', 'P', 'T')
    heads = {}
    for arm in arms:
        for seed in SEEDS:
            feats, original, u, c = backbone(src, records, seed, data, arm == 'T', True)
            targets = labels(rows, base, unit, risk, teacher, arm, seed)
            model, loss, trained = trainer(feats, original, x, y, rows, targets, seed)
            gated = compile_gate(model, feats, original)
            delta, visits, size = read(x, y, *gated, unit)
            i, j, target, _ = targets
            check(np.allclose(delta[i, j], trained * unit, rtol=1e-13, atol=1e-14)
                  and np.all(visits <= work), 'Posting replay')
            bound = read(x, y, u, c, unit)[0]
            key = f'{arm}{seed}'
            np.savez(out / f'{key}.npz', **{k: w.detach().cpu().numpy()
                                            for k, w in model.state_dict().items()})
            heads[key] = dict(loss=loss, metrics=measures(base + delta, rows).mean(0).tolist(),
                              reachable=float((bound[i, j][target > 0] > 0).mean()),
                              moved=float((trained[target > 0] > 0).mean()),
                              held=float((trained[target == 0] == 0).mean()),
                              signature=array_digest(*gated), size=size)
            print(key, loss)
    save(out / 'summary.json', dict(heads=heads, origin=HEADS, teacher=pin, arms=arms,
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
