"""Fit the four transfer procedures and freeze before reading outcomes."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_atom_distill import prediction
from l2_fiqa_run import parent, run, save
from l2_impact import features
from l2_impact_fit import fitting
from l2_partner import batch_data
from l2_residual_noise import ARMS, fit, objective, terms
from l2_scale_audit import POSTING
from l2_transfer_slates import TRANSFER, cohort

ANCHOR = '7b10dc7468c4febfe12722e8e53a3c5502bceeed297663d59c78afd575bb2490'


def inputs(roles, q, d):
    from l12_witness import idle

    source, _ = parent('u6201', TRANSFER)
    root, meta = parent('a6201', ANCHOR)
    check(meta['parent'] == TRANSFER, 'Source mismatch')
    with np.load(root / 'slates.npz', allow_pickle=False) as f:
        slates = dict(f)
    for k in ('ids', 'groups', 'folds'):
        np.testing.assert_array_equal(slates[k], roles[k])
    old, _ = parent('i5801', POSTING)
    with np.load(old / 'table.npz', allow_pickle=False) as f:
        table, perm = f['table'], f['perm']
    owners = sparse.load_npz(source / 'win.npz')
    idle()
    with np.load(source / 'tokens.npz', allow_pickle=False) as t:
        data = batch_data(q, owners, t['states'], t['offsets'], d.getnnz(axis=0), 'cuda')
    return features(data), slates, table, perm


def extend(x, base, keys, table, perm, name):
    lookup = perm[keys] if name == 'Identity' else keys
    z = torch.as_tensor(table[lookup], device=x.device).float()
    return torch.cat([x, z, base[:, :, None]], dim=2)


@torch.no_grad()
def decode(model, data, rows, table, perm, name):
    args = data['x'][rows], data['base'][rows], data['keys'][rows].cpu().numpy()
    x = extend(*args, table, perm, name)
    return prediction(model, dict(x=x, base=args[1])).cpu().numpy()


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    roles, q, d, _, _ = cohort()
    data, slates, table, perm = inputs(roles, q, d)
    files, traces = {}, {}
    for k in range(5):
        train = fitting(data, slates, d, k)
        ids = np.flatnonzero(slates['folds'] != k)
        held = np.flatnonzero(slates['folds'] == k)
        keys = data['keys'][ids].cpu().numpy()
        for name in ARMS:
            x = extend(train['x'], train['base'], keys, table, perm, name)
            t = dict(train, x=x)
            label = t['Sham' if name == 'Displaced' else 'Repair']
            model, history = fit(t, name, label)
            pred = decode(model, data, held, table, perm, name)
            y = prediction(model, t)
            np.testing.assert_allclose(objective(t, y, name, label).item(), history['final'],
                                       rtol=1.e-5, atol=1.e-7)
            mse, variance = terms(t, y, t['Repair'])
            values = dict(initial=history['initial'], final=history['final'],
                          fit_mse=mse.item(), variance=variance.item(),
                          evaluations=history['steps'][-1]['evaluations'])
            path = out / f'{name}-{k}.npz'
            with path.open('xb') as f:
                state = {j: v.detach().cpu().numpy() for j, v in model.state_dict().items()}
                np.savez(f, **state, held=held, pred=pred, losses=[s['loss'] for s in history['steps']])
            files[path.name] = digest(path)
            traces[path.name] = values
            print(k, name, values['fit_mse'], values['variance'], flush=True)
    files['freeze.json'] = save(out / 'freeze.json', dict(parent=ANCHOR, files=files))
    summary = dict(n=len(roles['ids']), models=len(traces), peak=torch.cuda.max_memory_allocated())
    return dict(parent=ANCHOR, codes=POSTING, files=files, summary=summary, traces=traces)


if __name__ == '__main__':
    run('L2.62c-fit', experiment, gpu=True)
