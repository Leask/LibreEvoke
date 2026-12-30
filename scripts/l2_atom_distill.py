"""Distil feasible per-key distributions. Fit partition only."""

import numpy as np
import torch

from l1_encode import check, digest
from l2_disjoint import ORDER
from l2_fiqa_run import parent, run
from l2_impact import impacts
from l2_impact_evaluate import TRAIN
from l2_impact_fit import fitting, inputs
from l2_impact_slates import cohort
from l2_partner import ViewHead
from l2_repair_solver import feasible
from l2_view_anchor import DOMAINS

TEACHER = '507e52d3c1610a24dcb695be37fa07a069ce3effc2053f03603cb01c0f67df4e'


def align(keys, base, src, w, x):
    result = np.zeros_like(w)
    for i, b in enumerate(base):
        mask = b > 0.
        active = keys[i, mask]
        order = np.argsort(active, kind='stable')
        match = w[i] > 0.
        np.testing.assert_array_equal(active[order], src[i, match])
        np.testing.assert_array_equal(b[mask][order], w[i, match])
        result[i, np.flatnonzero(mask)[order]] = x[i, match]
    feasible(base.astype(float), result)
    return result


def shuffle(base, teacher, ids):
    out = teacher.copy()
    for i, row in enumerate(base):
        rng = np.random.default_rng([25601, int(ids[i])])
        valid = np.flatnonzero(row > 0.)
        for a in range(0, len(valid), 8):
            group = valid[a:a + 8]
            ratios = teacher[i, group] / row[group]
            out[i, group] = row[group] * rng.permutation(ratios)
        out[i] *= row.sum() / out[i].sum()
    feasible(base, out)
    return out


def proportion(x):
    x = x.double()
    return x / x.sum(1, keepdim=True)


def divergence(p, q):
    p, q = proportion(p), proportion(q)
    return (p * (p.clamp_min(1.e-30).log() - q.clamp_min(1.e-30).log())).sum(1)


def distance(p, q):
    return (proportion(p) - proportion(q)).abs().sum(1) / 2.


def mse(pred, t):
    score = torch.bmm(pred.double()[:, None], t['docs'].double()).squeeze(1)
    diff = (score + t['lex']) / t['tau'] - t['frozen'] - t['Repair']
    return (diff.square() * t['valid']).sum(1) / t['valid'].sum(1)


@torch.no_grad()
def prediction(model, t):
    seq = torch.arange(len(t['x']), device=t['base'].device)
    return torch.cat([impacts(model, t['x'][ix], t['base'][ix]) for ix in seq.split(32)])


def learn(t, teacher, steps=4):
    device = t['base'].device
    torch.manual_seed(ORDER)
    rng = np.random.default_rng(ORDER)
    model = ViewHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for _ in range(steps):
        order = torch.as_tensor(rng.permutation(len(teacher)), device=device)
        for ids in order.split(32):
            optimizer.zero_grad(set_to_none=True)
            y = impacts(model, t['x'][ids], t['base'][ids])
            loss = divergence(teacher[ids], y).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        after = prediction(model, t)
        trace.append(dict(kl=divergence(teacher, after).mean().item(), mse=mse(after, t).mean().item()))
    return model, trace


def report(t, pred, goal, domains):
    losses = mse(pred, t).cpu().numpy()
    start = mse(t['base'], t).cpu().numpy()
    solved = (t['Repair'].abs().sum(1) == 0).cpu().numpy()
    result = dict(mse=float(losses.mean()), eliminated=float(1. - losses.mean() / start.mean()),
                  kl=divergence(goal, pred).mean().item(), moved=distance(pred, t['base']).mean().item(),
                  solved=float(losses[solved].mean()), conflict=float(losses[~solved].mean()))
    for name in DOMAINS:
        ids = domains == name
        result[name] = float(1. - losses[ids].mean() / start[ids].mean())
    check(np.isfinite(list(result.values())).all(), 'Statistics')
    return result


def advance(table):
    x = table['Atom']
    return x['eliminated'] >= .05 and all(
        x['kl'] < table[k]['kl'] and x['eliminated'] - table[k]['eliminated'] >= .03
        for k in ('Shuffle', 'Repair'))


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    source, ref = parent('f5501', TEACHER)
    models, r = parent('p5402', TRAIN)
    check(ref['parent'] == TRAIN and ref['fold'] == 0 and ref['summary']['decision'] == 'atom', 'Teacher')
    roles, q, d, _, _ = cohort()
    data, slates = inputs(roles, q, d)
    train = fitting(data, slates, d, 0)
    idx = np.flatnonzero(slates['folds'] != 0)
    domains = np.asarray(roles['sources'])[idx]
    base = train['base'].cpu().numpy().astype(float)
    keys = data['keys'][idx].cpu().numpy()
    with np.load(source / 'fit.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(slates['ids'][idx], a['ids'])
        x = align(keys, base, a['keys'], a['w'], a['weights'])
        control = shuffle(base, x, a['ids'])
        goal = torch.as_tensor(x, device='cuda')
        np.testing.assert_allclose(mse(goal, train).cpu().numpy(), a['err'][:, 1], atol=1.e-10)
        initial = mse(train['base'], train).cpu().numpy()
        np.testing.assert_allclose(initial, a['err'][:, 0], atol=1.e-10)
    targets = dict(Atom=goal, Shuffle=torch.as_tensor(control, device='cuda'))
    previous = ViewHead().to('cuda')
    with np.load(models / 'Repair-0.npz', allow_pickle=False) as z:
        previous.load_state_dict({k: torch.from_numpy(z[k]) for k in previous.state_dict()})
    stats = {k: report(train, y, goal, domains) for k, y in
             [('Native', train['base']), ('Repair', prediction(previous, train)),
              ('Goal', goal), ('Scrambled', targets['Shuffle'])]}
    np.testing.assert_allclose(stats['Repair']['mse'], r['traces']['Repair-0.npz'][-1]['repair_mse'],
                               rtol=1.e-10)
    files, traces = {}, {}
    for name, teacher in targets.items():
        model, trace = learn(train, teacher)
        stats[name] = report(train, prediction(model, train), goal, domains)
        path = out / f'{name}.npz'
        with path.open('xb') as f:
            np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
        files[path.name] = digest(path)
        traces[name] = trace
        print(name, stats[name], flush=True)
    return dict(parent=TEACHER, table=stats, traces=traces, files=files,
                summary=dict(training=len(idx), advance=advance(stats), peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    run('L2.56-atom', experiment, gpu=True)
