"""L4.1: query-only mass redistribution and human evidence contrasts."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from l4_encode import ROOT, check, load, save, sha, verify
from l4_panel import fit, pairs
from l4_score import LEX, bindings, encoded
from l4_wikiqa import stable


SEEDS = (41011, 41012, 41013)
ARMS = ('H', 'P', 'E')


def balance(original, proposed):
    """Correct the FP16 residual in one representable live slot if possible."""
    check(np.isfinite(proposed).all() and (original.max(axis=1) > 0).all(), 'Mass input')
    live = original > 0
    pred = np.where(live, proposed.clip(2. ** -24, 65504.), 0.).astype(np.float16).astype(float)
    residual = original.astype(float).sum(1) - pred.sum(1)
    trial = pred + residual[:, None]
    valid = live & (trial > 0) & (trial <= 65504.) & (trial.clip(0, 65504).astype(np.float16) == trial)
    # Use the coordinate with the least additional squared rounding error.
    error = (trial - proposed) ** 2 - (pred - proposed) ** 2
    best = np.where(valid, error, np.inf).argmin(1)
    ok = valid.any(1)
    ii = np.flatnonzero(ok)
    pred[ii, best[ii]] += residual[ii]
    pred[~ok] = original[~ok]
    check(np.array_equal(pred > 0, live) and np.array_equal(pred, pred.astype(np.float16))
          and np.array_equal(pred.sum(1), original.astype(float).sum(1)), 'Mass conservation')
    return pred, int((~ok).sum())


def inputs(q, basis):
    w = q['weights'].astype(float)
    h = q['context'].astype(float) * math.sqrt(128)
    e = basis[q['keys']].astype(float) * math.sqrt(128)
    share = w / w.sum(1, keepdims=True)
    mean = (share[:, :, None] * h).sum(1, keepdims=True)
    rel = np.log((share * (w > 0).sum(1, keepdims=True)).clip(1e-12))
    x = np.concatenate([h, e, h * e, np.broadcast_to(mean, h.shape), rel[:, :, None]], axis=2)
    check(np.isfinite(x).all(), 'Features')
    return x.astype(np.float32), w


def network():
    head = nn.Sequential(nn.Linear(513, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 1, bias=False))
    nn.init.zeros_(head[-1].weight)
    return head


def predict(head, x, w):
    logits = head(x).squeeze(-1).double()
    values = w * (2 * logits.tanh()).exp()
    soft = values * (w.sum(1, keepdim=True) / values.sum(1, keepdim=True))
    rounded, count = balance(w.cpu().numpy(), soft.detach().cpu().numpy())
    exact = torch.from_numpy(rounded).to(w.device)
    return exact + (soft - soft.detach()), count


def discount(r):
    return 1 / math.log2(1 + r) if r <= 10 else 0.


def targets(panel, q, d, scores, locations):
    """Only explicit judgments yield gradients; rank discounts are frozen."""
    qids, slopes, fixed, weight, guard, wins = [], [], [], [], [], []
    pos_i, pos, pos_norm = [], [], []
    refs, ei, ew, labels = [], [], [], []
    lookup = {(x['i'], x['j']): x for x in locations}
    for i, item in enumerate(panel):
        docs = {}
        f = scores['frozen'][i]
        bm = scores['bm25'][i]
        ranks = np.argsort(-f, kind='stable').argsort() + 1
        npos = sum(max(mark['labels']) for mark in item['marks'].values())
        nloc = sum((i, int(key)) in lookup for key in item['marks'])
        for key, mark in item['marks'].items():
            j = int(key)
            buckets = bindings(q, d, i, j, mark)
            docs[j] = buckets.sum(0)
            check(abs(docs[j] @ q['weights'][i].astype(float) + LEX * bm[j] - f[j]) < 1e-12,
                  'Reference score')
            if max(mark['labels']):
                pos_i.append(i)
                pos.append(docs[j])
                pos_norm.append(1 / npos)
            if (i, j) in lookup:
                row = lookup[i, j]
                check(mark['labels'][row['y']] == 1, 'Evidence target')
                refs.append(buckets[[1, 0] if row['y'] == 0 else [0, 1]])
                ei.append(i)
                ew.append(1 / nloc)
                labels.append([row['control'], row['y']])
        start = len(weight)
        for j, k in pairs(item):
            qids.append(i)
            slopes.append(docs[j] - docs[k])
            fixed.append(LEX * (bm[j] - bm[k]))
            weight.append(.1 + abs(discount(ranks[j]) - discount(ranks[k])))
            guard.append(min(f[j] - f[k], .05))
            wins.append(float(ranks[j] < ranks[k]))
        if len(weight) > start:
            total = sum(weight[start:])
            weight[start:] = [x / total for x in weight[start:]]
    check(len(refs) == len(lookup) > 0 and qids, 'No supervision')
    return dict(qids=qids, slopes=slopes, fixed=fixed, weight=weight, guard=guard, wins=wins,
                pos_i=pos_i, pos=pos, pos_norm=pos_norm, refs=refs, ei=ei, ew=ew, labels=labels)


def losses(v, w, t):
    def dot(x, y):
        return (x * y).sum(-1)

    diff = dot(v[t['qids']], t['slopes']) + t['fixed']
    protect = ((t['guard'] - diff).relu() / .05).square()
    rank = ((fn.softplus(-diff / .05) + protect * t['wins']) * t['weight']).sum()
    keep = dot((w - v)[t['pos_i']], t['pos'])
    positive = ((keep.relu() / .05).square() * t['pos_norm']).sum()
    ratio = w.clamp_min(1e-20) / v.clamp_min(1e-20)
    kl = (w * ratio.log() / w.sum(1, keepdim=True)).sum()
    credit = dot(t['refs'], v[t['ei'], None, :])
    original = dot(t['refs'], w[t['ei'], None, :])
    check(bool((credit > 0).all()), 'Lost evidence support')
    selected = credit.gather(1, t['labels'])
    drop = (original.gather(1, t['labels']) - selected).relu()
    loc = (-(selected / credit.sum(1, keepdim=True)).log() + (drop / .05).square())
    aux = (loc * t['ew'][:, None]).sum(0)
    return (rank + positive + .1 * kl + .25 * fn.pad(aux, (1, 0))) / len(w)


def tensors(raw, device):
    return {k: torch.as_tensor(np.asarray(v), device=device,
                               dtype=torch.long if k in ('qids', 'pos_i', 'ei', 'labels')
                               else torch.float64) for k, v in raw.items()}


def train(seed, arm, x, w, t, extra=None):
    torch.manual_seed(seed)
    head = network().to(w.device)
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    repairs = 0
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        v, count = predict(head, x, w)
        if not step:
            check(torch.equal(w, v), 'Not identity')
        repairs += count
        loss = losses(v, w, t)[ARMS.index(arm)]
        if extra is not None:
            loss = loss + extra(v)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        v, count = predict(head, x, w)
        check(bool(torch.isfinite(v).all()) and not torch.equal(v, w), 'No update')
        stats = dict(reverted_steps=repairs, reverted_rows=count,
                     changed=int((v != w).any(1).sum()),
                     turnover=float((((v - w).abs().sum(1) / w.sum(1)) / 2).mean()))
    return {k: a.cpu().numpy() for k, a in head.state_dict().items()}, stats


def main(out, name, pin, train_name, train_pin):
    src = verify(ROOT / 'runs' / name, pin)
    data = verify(ROOT / 'runs' / train_name, train_pin)
    docs, mask, panel = fit()
    q = encoded(data, 'query', [x['query'] for x in panel])
    d = encoded(src, 'document', docs)
    with np.load(data / 'scores.npz', allow_pickle=False) as f:
        scores = dict(f)
    locations = json.loads((data / 'locations.json').read_text())
    check(all(mask[x['j']] for x in locations), 'Training documents')
    panel = panel[:144]
    device = 'cuda'
    torch.use_deterministic_algorithms(True)
    model, _ = load()
    # The fixed dictionary is an encoder parameter, not a query-specific label.
    basis = fn.normalize(model.head.W_enc.T.float() @ model.head.lift.weight.float(), dim=1)
    basis = basis.cpu().numpy()
    del model
    np.save(out / 'basis.npy', basis, allow_pickle=False)
    q = {k: v[:len(panel)] for k, v in q.items()}
    x, w = [torch.from_numpy(a).to(device) for a in inputs(q, basis)]
    t = tensors(targets(panel, q, d, scores, locations), device)
    summary = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f'{seed}-{arm}'
            weights, stats = train(seed, arm, x, w, t)
            np.savez(out / (key + '.npz'), **weights)
            summary[key] = stats
            print(key, stable(stats))
    save(out / 'summary.json', dict(arms=summary, code=sha(Path(__file__)),
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
