"""Train small document-only residuals on legal permutations, never query features."""

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import calibration, support
from l4_axis_eval import overlap
from l4_axis_fit import SEEDS, features
from l4_choice import archive, dictionary
from l4_decide import ROUTE
from l4_ladder import load
from l4_prior_labels import DRAWS, FOLDS, STEPS
from l4_repair import verified
from l4_response_fit import enable
from l4_run import check, save
from l4_switch_fresh import documents

TRAIN = 'RCZ'
MODELS = 'SGRCZX'


def relation(h):
    unit = nn.functional.normalize(h, dim=-1)
    return torch.bmm(unit, unit.transpose(1, 2))


def geometry(d, y, idf, atoms, device):
    def tensor(a):
        return torch.as_tensor(a, device=device)

    local = tensor(features(d, y)) / math.sqrt(128.)
    h, center = local.chunk(2, dim=-1)
    pos = tensor(y['pos'].astype(np.int32))
    shared = (pos[:, :, None] == pos[:, None, :]) & (pos[:, :, None] >= 0)
    atom = tensor(atoms)[tensor(y['keys'].astype(np.int64))]
    base = [tensor(idf[y['keys']]) / 4., tensor(overlap(d, y)), h.norm(dim=2),
            nn.functional.cosine_similarity(h, center, dim=2),
            shared.float().mean(2), relation(atom).mean(2)]
    return base, [relation(h), relation(atom), shared]


def design(common, table, seed, device):
    base, similarities = common
    merit = torch.as_tensor(table['merit'], device=device, dtype=torch.float64)
    c = torch.as_tensor(table[str(seed)], device=device).float() / 127.
    valid = c != 0
    check((merit[valid] > 0).all() and (valid.sum(1) >= 3).all(), 'Support')
    prior = merit.clamp_min(1e-30).log()
    rel = prior - prior.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
    unary = torch.stack([*base, rel.clamp_min(-5.), c, c.abs(),
                         c.sign(), rel.exp() * c.abs()], -1).float()
    # Axis one is the earlier choice, axis two the currently scored key.
    signed = c[:, :, None] * c[:, None, :]
    pair = torch.stack([*similarities, signed, signed.sign(),
                        c.abs()[:, :, None].expand_as(signed)], -1).float()
    return prior, valid, unary, pair


def network(dim, seed, device):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 1))
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    return net.to(device)


def logits(net, arm, batch, ids, history):
    prior, valid, unary, pair = batch
    n, width = len(ids), valid.shape[1]
    alive = valid[ids]
    context = unary.new_zeros((n, width, pair.shape[-1]))
    if history.shape[1]:
        alive.scatter_(1, history, False)
        if arm in ('C', 'Z'):
            context = pair[ids[:, None], history].mean(1)
    step = unary.new_full((n, width, 1), history.shape[1] / 2.)
    x = torch.cat((unary[ids], step, context), -1)
    residual = math.log(2.) * net(x).squeeze(-1).tanh()
    score = residual.double()
    if arm != 'Z':
        score = score + prior[ids]
    return score.masked_fill(~alive, -torch.inf)


@torch.no_grad()
def greedy(net, arm, batch, ids):
    path = ids.new_empty((len(ids), 0))
    for _ in range(3):
        score = logits(net, arm, batch, ids, path)
        path = torch.cat((path, score.argmax(1, keepdim=True)), 1)
    return path.cpu().numpy().astype(np.uint8)


def objective(net, arm, batch, ids, paths):
    loss = []
    for t in range(3):
        values = logits(net, arm, batch, ids, paths[:, :t])
        loss.append(nn.functional.cross_entropy(values, paths[:, t]))
    return torch.stack(loss).mean()


def fit(batch, targets, seed, arm):
    device = batch[0].device
    ids = torch.as_tensor(targets['ids'], device=device).repeat_interleave(DRAWS)
    paths = torch.as_tensor(targets['paths'], device=device, dtype=torch.long)
    dim = batch[2].shape[-1] + 1 + batch[3].shape[-1]
    net = network(dim, seed, device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    log = []
    for i in range(STEPS + 1):
        # Re-evaluate on the first draw at the end; never select a checkpoint.
        start = (i % STEPS) * DRAWS
        draw = paths[:, start:start + DRAWS].reshape(-1, 3)
        opt.zero_grad(set_to_none=True)
        loss = objective(net, arm, batch, ids, draw)
        if i in (0, STEPS):
            log.append(float(loss.detach()))
        if i < STEPS:
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    check(np.isfinite(log).all(), 'Nonfinite fit')
    return net.eval(), log


def replay(out, key, net, arm, batch, ids, seed):
    first = greedy(net, arm, batch, ids)
    archive(out, key, net)
    saved = network(net[0].in_features, seed, ids.device)
    saved.load_state_dict({k: torch.from_numpy(v) for k, v in load(out, key).items()})
    other = greedy(saved.eval(), arm, batch, ids.flip(0))
    check(np.array_equal(first, other[::-1]), 'Restored decision drift')
    return first


def changed(a, b):
    return int((np.sort(a, 1) != np.sort(b, 1)).any(1).sum())


def main(out, name, pin):
    enable()
    labels, meta = verified(name, pin)
    bank, info = verified(*meta['source'])
    check(meta['folds'] == FOLDS and meta['steps'] == STEPS and
          meta['draws'] == DRAWS, 'Recipe')
    table = load(bank, 'docs')
    idf, unit = calibration('j18', ROUTE)
    docs, d, _ = documents()
    y = support(d, idf, 96)
    check(np.array_equal(y['keys'], table['keys']) and unit == info['unit'], 'Basis')
    common = geometry(d, y, idf, dictionary(), 'cuda')
    ids = torch.arange(len(docs), device='cuda')
    results = {}
    for seed in SEEDS:
        batch = design(common, table, seed, 'cuda')
        static = table[f'S{seed}']
        dim = batch[2].shape[-1] + 1 + batch[3].shape[-1]
        prior = greedy(network(dim, seed, 'cuda'), 'C', batch, ids)
        check(np.array_equal(prior, static), 'Zero residual changed S')
        for fold in FOLDS:
            key = f'{fold}{seed}'
            targets = load(labels, key)
            paths = dict(S=static, G=table[f'G{seed}'])
            trace = {}
            for arm in TRAIN:
                net, trace[arm] = fit(batch, targets, seed, arm)
                paths[arm] = replay(out, key + arm, net, arm, batch, ids, seed)
                if arm == 'C':
                    paths['X'] = greedy(net, 'X', batch, ids)
            check(np.array_equal(paths['C'][:, 0], paths['X'][:, 0]), 'First choice')
            diff = {a + b: changed(paths[a], paths[b])
                    for a, b in ('CS', 'RS', 'CR', 'CX')}
            np.savez(out / f'{key}.npz', **paths)
            results[key] = dict(changed=diff, loss=trace)
            print(key, diff, flush=True)
    admit = all(min(x['changed'][k] for k in ('CS', 'RS', 'CR')) > 0
                for x in results.values())
    save(out / 'summary.json', dict(source=[name, pin], ready=admit, results=results,
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
