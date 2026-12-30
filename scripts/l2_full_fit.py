"""Whole-fit line search for the unchanged centered impact model."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_atom_distill import TEACHER, align, divergence, prediction, report, shuffle
from l2_disjoint import ORDER
from l2_fiqa_run import parent, run
from l2_impact import error, impacts
from l2_impact_fit import fitting, inputs
from l2_impact_slates import SOURCE, cohort
from l2_partner_mine import scores
from l2_posting_features import conditional
from l2_posting_fit import decide, reload_model
from l2_scale_audit import POSTING
from l2_shift import SCALE, Centered, inspect
from l2_token_budget import ownership

SHIFT = '7e447d586a6cba6bf8eabfa99b86ed04d319d9548ea16d7e336a0905c99a7bf1'


def objective(t, weights, kind, label):
    if kind == 'KL':
        return divergence(label, weights).mean()
    check(kind == 'Score', 'Unknown objective')
    values = scores(weights, t['docs'], t['lex']) / t['tau']
    return error(values - t['frozen'], label, t['valid'])


def fit(t, kind, label, steps=32):
    torch.manual_seed(ORDER)
    model = Centered().to(label.device)
    torch.testing.assert_close(prediction(model, t), t['base'], atol=0., rtol=0.)
    opt = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=1, max_eval=25, history_size=10,
                            line_search_fn='strong_wolfe')
    trace = []
    evaluations = 0

    def loss():
        weights = impacts(model, t['x'], t['base'])
        return objective(t, weights, kind, label)

    def closure():
        nonlocal evaluations
        opt.zero_grad(set_to_none=True)
        value = loss()
        value.backward()
        evaluations += 1
        return value

    with torch.no_grad():
        last = loss().item()
    start = last
    for _ in range(steps):
        old = opt.step(closure).item()
        with torch.no_grad():
            actual = loss().item()
            grad = torch.stack([p.grad.square().sum() for p in model.parameters()]).sum().sqrt().item()
        check(np.isfinite([old, actual, grad]).all() and abs(last - old) <= 1.e-7
              and actual <= last + 1.e-7, 'Nonmonotone optimization')
        trace.append(dict(loss=actual, last_closure_gradient=grad, evaluations=evaluations))
        last = actual
    return model, dict(initial=start, final=last, steps=trace)


def result(kind, stats, diag):
    p = stats['Posting']
    active = diag['Posting']['used']
    healthy = active['slope'] > .1 and active['saturated'] < .1
    if kind == 'KL':
        return dict(healthy=healthy, **decide(stats))
    fit_signal = p['eliminated'] >= .05 and all(
        p['eliminated'] - stats[k]['eliminated'] >= .03 for k in ('Atom', 'Displaced'))
    geometry = fit_signal and p['eliminated'] - stats['Identity']['eliminated'] >= .03
    return dict(healthy=healthy, fit_signal=fit_signal, geometry=geometry)


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    _, receipt = parent('c6001', SHIFT)
    check(receipt['parent'] == SCALE and receipt['summary']['healthy'], 'Centering')
    source, _ = parent('u5401', SOURCE)
    folder, _ = parent('f5501', TEACHER)
    old, _ = parent('i5801', POSTING)
    roles, q, d, _, _ = cohort()
    with np.load(old / 'table.npz', allow_pickle=False) as f:
        table, perm = f['table'], f['perm']
    data, slates = inputs(roles, q, d)
    t = fitting(data, slates, d, 0)
    idx = np.flatnonzero(slates['folds'] != 0)
    domains = np.asarray(roles['sources'])[idx]
    keys = data['keys'][idx].cpu().numpy()
    base = t['base'].cpu().numpy().astype(float)
    owners = ownership(sparse.load_npz(source / 'win.npz'), idx, keys, base)
    with np.load(folder / 'fit.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ids'], slates['ids'][idx])
        true = align(keys, base, a['keys'], a['w'], a['weights'])
        other = shuffle(base, true, a['ids'])
    target = torch.as_tensor(true, device='cuda')
    files, diag, traces, stats, summary = {}, {}, {}, {}, {}
    for kind in ('KL', 'Score'):
        diag[kind], traces[kind] = {}, {}
        stats[kind] = {k: receipt['table'][k] for k in ('Native', 'Atom')}
        for name in ('Posting', 'Identity', 'Displaced'):
            lookup = perm[keys] if name == 'Identity' else keys
            code = torch.as_tensor(table[lookup], device='cuda').float()
            train = dict(t, x=torch.cat([t['x'], code, t['base'][:, :, None]], dim=2))
            if kind == 'KL':
                label = target if name != 'Displaced' else torch.as_tensor(other, device='cuda')
            else:
                label = train['Sham' if name == 'Displaced' else 'Repair']
            model, history = fit(train, kind, label)
            traces[kind][name] = history
            path = out / f'{kind}-{name}.npz'
            with path.open('xb') as f:
                np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
            files[path.name] = digest(path)
            restored = reload_model(path, Centered)
            pred = prediction(restored, train)
            torch.testing.assert_close(prediction(model, train), pred, atol=0., rtol=0.)
            np.testing.assert_allclose(history['final'], objective(train, pred, kind, label).item(),
                                       rtol=1.e-5, atol=1.e-7)
            diag[kind][name] = inspect(restored, train['x'], base)
            entry = report(t, pred, target, domains)
            entry.update(conditional(base, true, pred.cpu().numpy(), owners))
            stats[kind][name] = entry
            print(kind, name, history['final'], entry['eliminated'], flush=True)
        summary[kind] = result(kind, stats[kind], diag[kind])
    return dict(parent=SHIFT, files=files, traces=traces, table=stats, diag=diag,
                summary=dict(**summary, peak=torch.cuda.max_memory_allocated(), training=len(idx)))


if __name__ == '__main__':
    run('L2.61-full-fit', experiment, gpu=True)
