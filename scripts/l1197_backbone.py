"""Paired last-block adapters on the pinned SlideOn document encoder."""

from contextlib import contextmanager
import math

import numpy as np
import torch
from torch import nn

from l1_encode import check

SEED = 119701
RANK = 4
STEPS = 96
LR = .001
ARMS = ('standard', 'robust')


class Update(nn.Module):
    def __init__(self, layer, rng):
        super().__init__()
        a = torch.randn(RANK, layer.in_features, generator=rng)
        self.a = nn.Parameter(a / math.sqrt(layer.in_features))
        self.b = nn.Parameter(torch.zeros(layer.out_features, RANK))

    def forward(self, x):
        return nn.functional.linear(nn.functional.linear(x.float(), self.a), self.b)

    def add(self, module, args, y):
        return y + self(args[0]).to(y.dtype)


def targets(model):
    return [layer.mlp.Wo for layer in model.backbone.layers[-2:]]


def create(model, seed):
    rng = torch.Generator().manual_seed(seed)
    return nn.ModuleList([Update(layer, rng) for layer in targets(model)])


@contextmanager
def applied(model, head):
    handles = []
    try:
        for layer, delta in zip(targets(model), head, strict=True):
            handles.append(layer.register_forward_hook(delta.add))
        yield
    finally:
        for h in handles:
            h.remove()


def transport(base, raw, predicted):
    usable = raw > 0.
    ratio = predicted / torch.where(usable, raw, torch.ones_like(raw))
    scale = torch.where(usable, ratio.clamp(.75, 1.25), torch.ones_like(raw))
    return (base * scale).half().float()


def margin_loss(semantic, lexical, scale, robust):
    b = lexical.clamp(max=0.) if robust else lexical
    z = -(semantic + b) / scale
    return torch.logsumexp(torch.cat((torch.zeros_like(z[:, :1]), z), dim=1), 1).mean()


def preserve(current, initial, scale):
    hinge = (initial.clamp(max=scale) - current).relu()
    return (hinge * (initial > 0.)).mean() / scale


def sample(tasks, links, seed, steps=STEPS):
    rng = np.random.default_rng(seed)
    result = {}
    for name, m in [('dual', 2), ('agree', 1), ('ordinary', 1)]:
        rows = tasks[name]
        ids = links[rows[:, 0]]
        order = np.argsort(ids, kind='stable')
        _, starts, counts = np.unique(ids[order], return_index=True, return_counts=True)
        g = rng.integers(len(starts), size=(steps, m))
        local = order[starts[g] + rng.integers(counts[g])]
        all_rows = rng.integers(len(rows), size=(steps, m))
        result[name] = rows[np.column_stack((all_rows, local))]
    return result


def tensor(x):
    return torch.as_tensor(x, device='cuda')


def batch(model, tokenizer, titles, ids):
    prefix = model.settings['prompts']['document']
    data = tokenizer([prefix + titles[i] for i in ids], padding=True, truncation=False,
                     return_tensors='pt').to('cuda')
    check(data.input_ids.shape[1] <= 8192, 'Long input')
    return dict(input_ids=data.input_ids, attention_mask=data.attention_mask, task='document')


def output(model, batch_data, head=None):
    if head is None:
        with torch.no_grad():
            return model(**batch_data)['sentence_embedding']
    with applied(model, head):
        return model(**batch_data)['sentence_embedding']


def initialization(model, seed):
    heads = {k: create(model, seed).cuda() for k in ARMS}
    for a, b in zip(*[h.parameters() for h in heads.values()], strict=True):
        check(torch.equal(a, b), 'Not paired')
    return heads


def fit(model, tokenizer, titles, q, d, keys, lex, schedule, scale, seed):
    heads = initialization(model, seed)
    opt = {k: torch.optim.AdamW(v.parameters(), lr=LR, weight_decay=0.) for k, v in heads.items()}
    trace = {k: [] for k in ARMS}
    for step in range(len(schedule['dual'])):
        events = [schedule[k][step] for k in ('dual', 'agree', 'ordinary')]
        edge = np.concatenate([e.ravel() for e in events])
        query, product = keys[edge].T
        ids, item = np.unique(product, return_inverse=True)
        data = batch(model, tokenizer, titles, ids)
        base = tensor(d[ids].toarray()).float()
        query_weight = tensor(q[query].toarray()).float()
        raw = output(model, data)
        indices = tensor(item)

        def margins(x):
            total = (query_weight * x[indices]).sum(1)
            return (total[::2] - total[1::2]).split([8, 4, 2])

        initial = margins(base)
        b = tensor(lex[edge]).float()
        offsets = (b[::2] - b[1::2]).split([8, 4, 2])
        for name, head in heads.items():
            opt[name].zero_grad(set_to_none=True)
            y = output(model, data, head)
            encoded = transport(base, raw, y)
            if not step:
                check(torch.equal(y, raw) and torch.equal(encoded, base), 'Zero update drift')
            current = margins(encoded)
            loss = margin_loss(current[0].reshape(-1, 2), offsets[0].reshape(-1, 2),
                               scale, name == 'robust')
            retain = sum(preserve(current[i] + offsets[i], initial[i] + offsets[i], scale)
                         for i in (1, 2)) / 2.
            (loss + retain).backward()
            norm = nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            if not step:
                check(float(norm) > 0., 'Zero gradient')
            opt[name].step()
            trace[name].append([loss.item(), retain.item(), norm.item()])
        if (step + 1) % 32 == 0:
            print('optimizer', step + 1, trace['robust'][-1], flush=True)
    for name, head in heads.items():
        check(np.isfinite(trace[name]).all(), 'Nonfinite trace')
        check(all(float(l.b.detach().norm()) > 0 for l in head), 'No update')
    return heads, trace


@torch.no_grad()
def encode(model, tokenizer, titles, d, held, heads):
    out = {name: d.copy() for name in heads}
    order = held[np.argsort([len(titles[i]) for i in held], kind='stable')]
    missing = 0
    for start in range(0, len(order), 16):
        ids = order[start:start + 16]
        data = batch(model, tokenizer, titles, ids)
        row = np.repeat(np.arange(len(ids)), np.diff(d.indptr)[ids])
        pos = np.concatenate([np.arange(d.indptr[i], d.indptr[i + 1]) for i in ids])
        pick = tensor(row), tensor(d.indices[pos].astype(int))
        base = tensor(d.data[pos]).float()
        old = output(model, data)[pick]
        missing += int((old == 0.).sum())
        for name, head in heads.items():
            new = output(model, data, head)[pick]
            updated = transport(base, old, new).cpu().numpy()
            check(np.isfinite(updated).all() and (updated > 0.).all(), 'Support')
            out[name].data[pos] = updated
        if start % 8192 == 0:
            print('document', start, len(order), flush=True)
    return out, missing
