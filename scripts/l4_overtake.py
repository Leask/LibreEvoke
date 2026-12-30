"""L4.1b: penalize new intrusions above a previously leading positive."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_credit import ARMS, SEEDS, balance, inputs, targets, tensors, train
from l4_encode import ROOT, check, save, sha, supply, verify
from l4_eval import evaluate, read_heads, summarize
from l4_judge import interval
from l4_panel import fit
from l4_score import LEX, baseline, encoded, ranks, semantic, traverse
from l4_trace import crossings
from l4_wikiqa import stable


class Overtake:
    """All training documents participate, but only new crossings incur loss."""

    def __init__(self, panel, mask, q, d, scores, device):
        bank = semantic(d)[mask]
        directions = np.stack([bank[:, keys].toarray() for keys in q['keys']])
        docs = np.flatnonzero(mask)
        pairs, eligible = [], []
        for i, item in enumerate(panel):
            unknown = ~np.isin(docs, list(map(int, item['marks'])))
            frozen = scores['frozen'][i]
            for k, mark in item['marks'].items():
                j = int(k)
                check(mask[j], 'Nontraining document')
                if max(mark['labels']):
                    pairs.append([i, int(np.searchsorted(docs, j))])
                    eligible.append(unknown & (frozen[docs] < frozen[j]))
        self.directions = torch.as_tensor(directions, device=device)
        self.lex = torch.as_tensor(LEX * scores['bm25'][:len(panel), mask], device=device)
        self.i, self.j = torch.as_tensor(pairs, device=device).T
        self.allowed = torch.as_tensor(np.asarray(eligible), device=device)
        self.owners = torch.arange(len(panel), device=device)[:, None] == self.i
        self.active = []
        self.reference = torch.as_tensor(scores['frozen'][:len(panel), mask], device=device)

    def __call__(self, weights):
        x = torch.bmm(self.directions, weights.unsqueeze(2)).squeeze(2) + self.lex
        if not self.active:
            check(torch.allclose(x, self.reference, rtol=0, atol=1e-12), 'Frozen training scores')
        excess = x[self.i] - x[self.i, self.j][:, None]
        peak = excess.masked_fill(~self.allowed, -torch.inf).max(1).values.relu()
        # A question may have several known positives; charge only the worst crossing.
        values = torch.where(self.owners, peak[None], 0.).max(1).values
        self.active.append(int((values > 0).sum()))
        return (values / .05).square().mean()


def fit_heads(out, corpus, cp, train_name, tp, heads, hp):
    docs, mask, panel = fit()
    data = verify(ROOT / 'runs' / train_name, tp)
    old = verify(ROOT / 'runs' / heads, hp)
    src = verify(ROOT / 'runs' / corpus, cp)
    d = encoded(src, 'document', docs)
    q = encoded(data, 'query', [x['query'] for x in panel])
    q = {k: v[:144] for k, v in q.items()}
    panel = panel[:144]
    with np.load(data / 'scores.npz', allow_pickle=False) as raw:
        scores = dict(raw)
    loc = json.loads((data / 'locations.json').read_text())
    basis = np.load(old / 'basis.npy', allow_pickle=False)
    np.save(out / 'basis.npy', basis, allow_pickle=False)
    t = tensors(targets(panel, q, d, scores, loc), 'cuda')
    x, w = [torch.from_numpy(a).cuda() for a in inputs(q, basis)]
    guard = Overtake(panel, mask, q, d, scores, 'cuda')
    summary = {}
    for seed in SEEDS:
        for arm in ARMS:
            guard.active.clear()
            weights, meta = train(seed, arm, x, w, t, guard)
            check(guard.active[0] == 0 and max(guard.active) > 0, 'No causal intervention')
            key = f'{seed}-{arm}'
            np.savez(out / (key + '.npz'), **weights)
            summary[key] = dict(meta, activated=sum(guard.active), peak=max(guard.active))
            print(key, stable(summary[key]))
    save(out / 'summary.json', dict(arms=summary, code=sha(Path(__file__).with_name('l4_credit.py')),
                                    peak=torch.cuda.max_memory_allocated()))


def mass(w, x):
    return np.abs(w - x.astype(float)).sum(1) / (2 * w.sum(1))


def match(w, a, b):
    w = w.astype(float)
    budget = np.minimum(mass(w, a), mass(w, b))
    adjusted = []
    for v in (a, b):
        ratio = budget / np.maximum(mass(w, v), 1e-30)
        val, _ = balance(w, w + (v - w) * ratio[:, None])
        adjusted.append(val)
    x, y = adjusted
    restore = (mass(w, x) == 0) | (mass(w, y) == 0)
    x[restore] = w[restore]
    y[restore] = w[restore]
    error = abs(mass(w, x) - mass(w, y))
    return x, y, error, int(restore.sum())


def readout(out, corpus, cp, old_eval, op, heads, hp):
    data = supply()
    docs = json.loads((data / 'docs.json').read_text())
    panel = json.loads((data / 'dev.json').read_text())
    d = encoded(verify(ROOT / 'runs' / corpus, cp), 'document', docs)
    old = verify(ROOT / 'runs' / old_eval, op)
    with np.load(old / 'query-0000.npz', allow_pickle=False) as raw:
        q = dict(raw)
    with torch.inference_mode():
        values, reverted = read_heads(verify(ROOT / 'runs' / heads, hp), q)
    fixed, base = baseline(docs, panel, q, d)
    check(json.loads((old / 'summary.json').read_text())['controls'] == base, 'Replay')
    f = fixed['frozen']
    table = {key: ranks(score, panel) for key, score in fixed.items()}
    fresh = {}
    ds = semantic(d)
    _, visits = traverse(semantic(q), ds)

    def score(v):
        sae, work = traverse(semantic(dict(q, weights=v)), ds)
        check(np.array_equal(work, visits), 'Changed budget')
        return sae + LEX * fixed['bm25']

    for name, v in values.items():
        table[name], fresh[name] = evaluate(score(v), f, panel)
    analysis = summarize(table, fresh)
    np.savez(out / 'weights.npz', **values)
    np.savez(out / 'metrics.npz', **table)
    effect, error, matched, original, zero = [], [], [], [], []
    with (np.load(old / 'weights.npz', allow_pickle=False) as before,
          np.load(old / 'metrics.npz', allow_pickle=False) as ref):
        for seed in SEEDS:
            name = f'{seed}-E'
            a, b = values[name], before[name]
            check(np.array_equal(ranks(score(b), panel), ref[name]), 'Prior arm replay')
            x, y, diff, count = match(q['weights'], a, b)
            zero.append(count)
            error.extend(diff.tolist())
            sx, sy = score(x), score(y)
            effect.append((ranks(sx, panel) - ranks(sy, panel))[:, 0])
            matched.append([int(crossings(f, s, panel)[:, 1].sum()) for s in (sx, sy)])
            original.append([int(crossings(f, score(v), panel)[:, 1].sum()) for v in (a, b)])
    delta = interval(np.mean(effect, axis=0))
    fewer = all(sum(a for a, _ in seq) < sum(b for _, b in seq) for seq in (matched, original))
    result = dict(study=analysis, matched_delta=delta, mean_error=float(np.mean(error)),
                  matched_crossings=matched, actual_crossings=original, matched_zero=zero,
                  reverted=reverted, pass_all=bool(analysis['direction'] and fewer
                                                   and delta[0] > 0 and np.mean(error) <= .001))
    save(out / 'summary.json', result)
    print(stable(result))


if __name__ == '__main__':
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    action = {'fit': fit_heads, 'read': readout}[sys.argv[-1]]
    action(Path(sys.argv[1]), *sys.argv[2:-1])
