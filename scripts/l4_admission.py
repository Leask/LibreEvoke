"""Document-local gain and harm prediction. Ranking labels are fit-only."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_abstain import split
from l4_axis_fit import SEEDS
from l4_choice import K, archive, dictionary
from l4_repair import inputs, verified
from l4_response import blocks
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest
from l4_switch import cost, inspect, setup

MAX_DOCS = 56
ARMS = 'FEONBPHUS'


def labels(alone, context):
    def harm(x):
        return (x[:, 1] > 0) | (x[:, 2] > 0) | (x[:, 4] > 1e-12) | (x[:, 5] > 0)

    benefit = (alone[:, 0] + context[:, 0]) / 2
    check((benefit <= 1).all(), 'Document has multiple owners')
    return np.stack([benefit, harm(alone) | harm(context)], 1).astype(np.float32)


def workload(views, queries):
    return sum(np.asarray(split(data[2], u).sign().sum(0)).ravel()
               for (_, _, data), u in zip(views, queries, strict=True))


def descriptors(d, y, idf, z, atoms):
    values = inputs(d, y, idf, z['c'], 'E')
    i, j = np.nonzero(z['code'])
    check(np.array_equal(np.bincount(i, minlength=len(values)),
                         np.full(len(values), K)), 'Expected three slots')
    token = values[i, j].reshape(len(values), K, -1).mean(1)
    axis = atoms[y['keys'][i, j]].reshape(len(values), K, -1).mean(1)
    top = np.sort(z['logits'], axis=1)[:, -4:]
    side = np.column_stack((z['priority'], top / 10., np.diff(top) / 5.))
    result = np.concatenate([token, axis, side], 1).astype(np.float32)
    check(np.isfinite(result).all(), 'Invalid input')
    return result


def net(dim, seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 2)).cuda()


def fit(x, target, seed, steps=80):
    model = net(x.shape[1], seed)
    batch, y = [torch.as_tensor(t, device='cuda') for t in (x, target)]
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        pred = blocks(model, batch[:, None, :])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, y, reduction='none').mean(0)
        if step in (0, steps):
            trace.append(loss.detach().tolist())
        if step < steps:
            loss.sum().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return model.eval(), trace


@torch.no_grad()
def predict(model, x):
    batch = torch.as_tensor(x, device='cuda')
    prob = blocks(model, batch[:, None, :])[:, 0].sigmoid()
    check(torch.isfinite(prob).all(), 'Nonfinite prediction')
    return prob.cpu().numpy()


def restore(path, key, dim, seed):
    model = net(dim, seed)
    with np.load(path / f'{key}.npz', allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model.eval()


def price(y, code, histogram):
    # Counts posting occurrences, not distinct documents.
    return np.asarray(split(y, code).sign() @ histogram).ravel()


def utility(prob, charge):
    gain, risk = prob.T
    return gain * (1. - risk) / (1. + charge)


def decide(prob, charge, cut):
    return (prob[:, 0] >= .5) & (prob[:, 1] < .5) & (utility(prob, charge) >= cut)


def prefix(rank, eligible, visits, budget, max_docs):
    """Grow a monotone prefix. Never split ties or search quality metrics."""
    opened = np.zeros_like(eligible)
    cut = 2.
    for level in np.unique(rank[eligible])[::-1]:
        trial = eligible & (rank >= level)
        work = cost(visits[:, trial].sum(1))
        if (trial.sum() > max_docs or work['total'] > budget['total']
                or work['p95'] > budget['p95']):
            break
        cut, opened = float(level), trial
    return cut, opened


def stratified(mask, counts, seed):
    rng = np.random.default_rng(seed)
    control = mask.copy()
    for v in np.unique(counts):
        ids = np.flatnonzero(counts == v)
        control[ids] = mask[rng.permutation(ids)]
    check(mask.sum() == control.sum() and counts[mask].sum() == counts[control].sum(),
          'Unequal work')
    return control


def masks(prob, sham, charge, cut, z, visits, seed):
    # Only E, O and F are deployable policies. Others are diagnostic matches.
    e = decide(prob, charge, cut)
    budget = cost(visits[:, e].sum(1))
    _, b = prefix(z['priority'], np.ones_like(e), visits, budget, len(e))

    def take(rank):
        ids = np.argsort(-rank, kind='stable')[:e.sum()]
        return np.isin(np.arange(len(rank)), ids)

    return dict(F=np.zeros_like(e), E=e, O=z['old'], N=take(z['priority']), B=b,
                P=take(utility(sham, charge)), H=take(prob[:, 0] / (1. + charge)),
                U=take(utility(prob, 0.)), S=stratified(e, visits.sum(0), seed))


def works(z):
    direct = np.arange(z['counts'].shape[1]) % 3 != 2
    return z['counts'][:, direct].reshape(-1, len(z['code']))


def admitted(stats):
    e, old = stats['E'], stats['O']
    return (e['dual'] > max(stats[k]['dual'] for k in 'ONPB')
            and e['pairs'] < old['pairs']
            and e['metrics'][0] > max(stats[k]['metrics'][0] for k in 'FO')
            and e['metrics'][1] >= stats['F']['metrics'][1] - 1e-12
            and all(e['work'][k] <= old['work'][k] for k in ('total', 'p95')))


def train(out, seed, z, atoms, views, idf, unit):
    _, d, _, y, _, _ = views[0][2]
    x = descriptors(d, y, idf, z, atoms)
    target = labels(z['alone'], z['context'])
    predictions, traces = [], {}
    for arm in ('E', 'P'):
        train_y = target if arm == 'E' else np.random.default_rng(seed).permutation(target)
        model, traces[arm] = fit(x, train_y, seed)
        pred = predict(model, x)
        archive(out, f'{arm}{seed}', model)
        rebuilt = restore(out, f'{arm}{seed}', x.shape[1], seed)
        idx = np.arange(len(x) - 1, -1, -3)
        check(np.array_equal(predict(rebuilt, x[idx]), pred[idx]), 'Prediction drift')
        predictions.append(pred)
    prob, sham = predictions
    histogram = workload(views, z['u'])
    visits = works(z)
    weight = price(y, z['code'], histogram)
    check(np.array_equal(visits.sum(0), weight) and weight.mean() > 0, 'Price drift')
    charge = weight / weight.mean()
    budget = cost(visits[:, z['old']].sum(1))
    cut, opened = prefix(utility(prob, charge), decide(prob, charge, 0.), visits, budget, MAX_DOCS)
    policies = masks(prob, sham, charge, cut, z, visits, seed)
    check(np.array_equal(opened, policies['E']), 'Threshold mismatch')
    stats, metrics = {}, {}
    for key, mask in policies.items():
        result, metrics[key] = inspect(views, unit, z, mask)
        result['labels'] = [int((mask & state).sum()) for state in
                            (target[:, 0] > 0, target[:, 1] > 0, ~target.any(1))]
        stats[key] = result
    check(stats['S']['work']['total'] == stats['E']['work']['total'], 'Cost matching')
    np.savez(out / f'{seed}.npz', histogram=histogram, prob=prob, sham=sham, **policies)
    np.savez(out / f'metrics{seed}.npz', **metrics)
    print(seed, [(k, stats[k]['docs'], stats[k]['dual'], stats[k]['pairs']) for k in ARMS])
    return dict(cut=cut, scale=float(weight.mean()), stats=stats, traces=traces,
                admitted=admitted(stats), signature=array_digest(z['code'] * opened[:, None]))


def main(out, name, pin):
    enable()
    source, meta = verified(name, pin)
    check(meta['admitted'], 'No feasible budget')
    views, _, idf, unit, *_ = setup(*meta['source'])
    atoms = dictionary()
    results = {}
    for seed in SEEDS:
        with np.load(source / f'{seed}.npz', allow_pickle=False) as z:
            result = train(out, seed, dict(z), atoms, views, idf, unit)
        check(result['stats']['O'] == dict(meta['results'][str(seed)]['prior'],
                                          labels=result['stats']['O']['labels']), 'Replay drift')
        results[str(seed)] = result
    save(out / 'summary.json', dict(source=[name, pin], results=results,
                                    admitted=all(x['admitted'] for x in results.values())))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
