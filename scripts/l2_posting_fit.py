"""FIT-only comparison of posting geometry against stable key identity."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_atom_distill import TEACHER, align, divergence, prediction, report, shuffle
from l2_disjoint import ORDER
from l2_fiqa_run import parent, run
from l2_impact import impacts
from l2_impact_fit import fitting, inputs
from l2_impact_slates import SOURCE, cohort
from l2_partner import ViewHead
from l2_posting_features import DIM, SEED, Interact, codes, conditional, derange
from l2_token_budget import ownership

ATOM = 'f7bf938843478cb3a5f3eb351c57326d11bfe942826e052b9a4e17d3d6e50c0e'
TOKEN = '1ca64775fc5a60d71d14e7d175bd353751a3846b57f13c5a430aaafdd5197a1e'


def fit(t, goal):
    device = goal.device
    torch.manual_seed(ORDER)
    model = Interact().to(device)
    torch.testing.assert_close(prediction(model, t), t['base'], atol=0., rtol=0.)
    rng = np.random.default_rng(ORDER)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for _ in range(4):
        order = torch.as_tensor(rng.permutation(len(goal)), device=device)
        for ids in order.split(32):
            opt.zero_grad(set_to_none=True)
            y = impacts(model, t['x'][ids], t['base'][ids])
            loss = divergence(goal[ids], y).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        trace.append(divergence(goal, prediction(model, t)).mean().item())
    return model, trace


def reload_model(path, cls):
    model = cls().to('cuda')
    with np.load(path, allow_pickle=False) as raw:
        model.load_state_dict({k: torch.from_numpy(raw[k]) for k in model.state_dict()})
    return model


def decide(table):
    p = table['Posting']
    fit_signal = (p['eliminated'] >= .05 and p['within'] <= .95 * table['Native']['within']
                  and p['within'] < table['Displaced']['within']
                  and all(p['eliminated'] - table[k]['eliminated'] >= .03 for k in ('Atom', 'Displaced')))
    i = table['Identity']
    return dict(fit_signal=fit_signal, geometry=fit_signal and p['eliminated'] - i['eliminated'] >= .03
                and p['within'] < i['within'])


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    root, prior = parent('t5601', ATOM)
    _, witness = parent('o5701', TOKEN)
    source, _ = parent('u5401', SOURCE)
    folder, _ = parent('f5501', TEACHER)
    check(prior['parent'] == witness['parent'] == TEACHER and witness['summary']['decision'] == 'within',
          'Training lineage')
    roles, q, d, _, _ = cohort()
    table = codes(d)
    df = d.getnnz(axis=0)
    perm = derange(df, table)
    check(table.shape == (32768, DIM) and np.isfinite(table).all(), 'Descriptor table')
    path = out / 'table.npz'
    with path.open('xb') as f:
        np.savez(f, table=table, perm=perm)
    files = {path.name: digest(path)}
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
    stats, traces = {}, {}

    def record(k, y):
        stats[k] = report(t, y, target, domains)
        stats[k].update(conditional(base, true, y.cpu().numpy(), owners))

    record('Native', t['base'])
    for k in ('Atom', 'Shuffle'):
        record(k, prediction(reload_model(root / f'{k}.npz', ViewHead), t))
        np.testing.assert_allclose(stats[k]['mse'], prior['table'][k]['mse'], rtol=1.e-10)
    np.testing.assert_allclose(stats['Native']['within'] / stats['Native']['kl'],
                               witness['summary']['within'], atol=1.e-10)
    for name in ('Posting', 'Identity', 'Displaced'):
        lookup = perm[keys] if name == 'Identity' else keys
        code = torch.as_tensor(table[lookup], device='cuda').float()
        train = dict(t, x=torch.cat([t['x'], code], dim=2))
        goal = target if name != 'Displaced' else torch.as_tensor(other, device='cuda')
        model, traces[name] = fit(train, goal)
        dest = out / f'{name}.npz'
        with dest.open('xb') as f:
            np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
        files[dest.name] = digest(dest)
        pred = prediction(reload_model(dest, Interact), train)
        torch.testing.assert_close(pred, prediction(model, train), atol=0., rtol=0.)
        record(name, pred)
        print(name, stats[name]['eliminated'], stats[name]['within'], flush=True)
    coverage = np.any(table[keys[base > 0.]] != 0., axis=1)
    return dict(parent=ATOM, token=TOKEN, feature_seed=SEED, files=files, table=stats, traces=traces,
                summary=dict(n=len(idx), coverage=float(coverage.mean()), bytes=table.nbytes,
                             peak=torch.cuda.max_memory_allocated(), **decide(stats)))


if __name__ == '__main__':
    run('L2.58-conditional-code', experiment, gpu=True)
