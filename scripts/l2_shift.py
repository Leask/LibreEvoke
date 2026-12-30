"""Remove common offsets, keeping the posting features and loss fixed."""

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
from l2_posting_features import Interact, conditional
from l2_posting_fit import ATOM, TOKEN, decide, reload_model
from l2_scale_audit import POSTING, audit
from l2_token_budget import ownership

SCALE = 'c69efc024981ce174b75616d57ac7f97e8f47248c59e4219774300771df68eae'


def center(g, w):
    average = (g.double() * w).sum(1, keepdim=True) / w.double().sum(1, keepdim=True)
    return torch.where(w > 0., g - average.to(g.dtype), 0.)


class Centered(Interact):
    def raw(self, x):
        return super().net(x[..., :-1]).squeeze(-1)

    def net(self, x):
        return center(self.raw(x), x[..., -1]).unsqueeze(-1)


@torch.no_grad()
def inspect(model, x, base):
    raw = torch.cat([model.raw(b) for b in x.split(32)]).cpu().numpy().astype(float)
    used = torch.cat([model.net(b).squeeze(-1) for b in x.split(32)]).cpu().numpy().astype(float)
    check(np.max(np.abs(np.sum(used * base, axis=1)) / base.sum(1)) < 1.e-5, 'Offset')
    return dict(raw=audit(raw, base), used=audit(used, base))


def fit(t, goal):
    device = goal.device
    torch.manual_seed(ORDER)
    model = Centered().to(device)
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
    _, scale = parent('s5901', SCALE)
    old, _ = parent('i5801', POSTING)
    check(scale['parent'] == POSTING and 'Posting' in scale['summary']['collapsed'], 'Saturation')
    with np.load(old / 'table.npz', allow_pickle=False) as f:
        table, perm = f['table'], f['perm']
    files, diag = {}, {}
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
        train = dict(t, x=torch.cat([t['x'], code, t['base'][:, :, None]], dim=2))
        goal = target if name != 'Displaced' else torch.as_tensor(other, device='cuda')
        model, traces[name] = fit(train, goal)
        dest = out / f'{name}.npz'
        with dest.open('xb') as f:
            np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
        files[dest.name] = digest(dest)
        restored = reload_model(dest, Centered)
        pred = prediction(restored, train)
        diag[name] = inspect(restored, train['x'], base)
        torch.testing.assert_close(pred, prediction(model, train), atol=0., rtol=0.)
        record(name, pred)
        print(name, stats[name]['eliminated'], stats[name]['within'], flush=True)
    gates = decide(stats)
    p = diag['Posting']['used']
    passed = p['slope'] > .1 and p['saturated'] < .1
    return dict(parent=SCALE, files=files, traces=traces, table=stats, diag=diag,
                summary=dict(**gates, healthy=passed, advance=passed and gates['geometry'],
                             peak=torch.cuda.max_memory_allocated(), training=len(idx)))


if __name__ == '__main__':
    run('L2.60-shift', experiment, gpu=True)
