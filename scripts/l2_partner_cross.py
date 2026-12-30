"""Locked support and amplitude attribution on the L2.52 frozen heads."""

import math

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import parent, run
from l2_marginal import metric
from l2_partner import ViewHead, batch_data, predict
from l2_partner_audit import encode
from l2_partner_evaluate import TRAIN
from l2_partner_fit import ANCHOR
from l2_partner_metrics import DRAWS, SEED, strata
from l2_view_anchor import VIEW, table, substrate, visit

READOUT = 'fb6c8774985830625b0fcac6336174577359e84e335b338220c79675d7cf70ae'


def distribute(base, original, keys, values):
    mask = torch.zeros_like(base).scatter(1, keys, values.gather(1, keys))
    mass = base.gather(1, original).double().sum(1, keepdim=True)
    return mask * (mass / mask.double().sum(1, keepdim=True)).float()


@torch.no_grad()
def crossed(model, data, rows):
    final, keys, rejected = predict(model, data, rows)
    keep = data['keep'][rows]
    base = data['base'][rows]
    features = torch.cat([data['states'][data['token'][rows]].float() * math.sqrt(768.),
                          data['features'][rows]], dim=-1)
    values = base * torch.exp(math.log(2.) * model.net(features).squeeze(-1).tanh())
    a = distribute(base, keep, keep, base)
    b = distribute(base, keep, keep, values)
    c = distribute(base, keep, keys, base)
    d = distribute(base, keep, keys, values)
    check(torch.equal(d, final) and torch.equal(a[rejected], c[rejected])
          and torch.equal(b[rejected], d[rejected]), 'Crossed replay')
    return torch.stack([a, b, c, d], dim=1)


def predictions(q, d, roles):
    from l12_witness import idle

    root, _ = parent('u5201', VIEW)
    folder, r = parent('p5201', TRAIN)
    check(r['parent'] == ANCHOR, 'Training')
    owners = sparse.load_npz(root / 'win.npz')
    idle()
    with np.load(root / 'tokens.npz', allow_pickle=False) as z:
        data = batch_data(q, owners, z['states'], z['offsets'], d.getnnz(axis=0), 'cuda')
    pred = np.zeros((len(roles['ids']), 4, data['base'].shape[1]), dtype=np.float32)
    for f in range(5):
        rows = np.flatnonzero(np.array(roles['folds']) == f)
        model = ViewHead().to('cuda')
        with np.load(folder / f'Paired-{f}.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['held'], rows)
            model.load_state_dict({k: torch.from_numpy(z[k]) for k in model.state_dict()})
            parts = [crossed(model, data, k) for k in torch.as_tensor(rows, device='cuda').split(32)]
            pred[rows] = torch.cat(parts).cpu().numpy()
            np.testing.assert_array_equal(pred[rows, 3], z['pred'])
    return {name: encode(q, pred[:, i]) for i, name in enumerate('ABCD')}


def decompose(scores):
    a, b, c, d = [scores[k] for k in 'ABCD']
    key = .5 * ((c - a) + (d - b))
    amp = .5 * ((b - a) + (d - c))
    np.testing.assert_allclose(key + amp, d - a, atol=1.e-15, rtol=0.)
    return dict(total=d - a, support=key, amplitude=amp, interaction=(d - c) - (b - a), diff=key - amp)


def analyze(roles, scores):
    effect = decompose(scores)
    report = {}
    for label, groups in strata(roles).items():
        rng = np.random.default_rng(SEED)
        x = np.stack(list(effect.values()), axis=1)
        if label == 'pairs':
            x = x[:roles['paired']].reshape(-1, 2, len(effect), 2).mean(1)
        point = np.mean([x[g].mean(0) for g in groups], axis=0)
        samples = np.zeros((DRAWS, len(effect), 2))
        for g in groups:
            for start in range(0, DRAWS, 128):
                idx = rng.integers(len(g), size=(128, len(g)))
                samples[start:start + 128] += x[g][idx].mean(1) / len(groups)
        report[label] = {k: dict(mean=point[j].tolist(),
                                 ci=np.percentile(samples[:, j], [2.5, 97.5], axis=0).T.tolist())
                         for j, k in enumerate(effect)}
    return report


def classify(r):
    total = r['total']['mean'][0]
    lo, hi = r['diff']['ci'][0]
    if total < 0 and hi < 0 and r['support']['mean'][0] < total / 2:
        return 'support'
    if total < 0 and lo > 0 and r['amplitude']['mean'][0] < total / 2:
        return 'amplitude'
    return 'unresolved'


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    reference, info = parent('v5201', READOUT)
    check(info['parent'] == TRAIN and not info['summary']['ordinary'], 'Readout')
    anchor, _ = parent('a5201', ANCHOR)
    roles, q, d, lq, ld = substrate()
    with np.load(anchor / 'anchors.npz', allow_pickle=False) as z:
        scale = z['alpha'][roles['folds']]
        np.testing.assert_array_equal(z['ids'], roles['ids'])
    queries = predictions(q, d, roles)
    check((queries['A'] != cut(q, 64)).nnz == 0, 'Original')
    dt, lt = d.T.tocsr(), ld.T.tocsr()
    terms = visit(lq, lt)
    work = {k: visit(v, dt) + terms for k, v in queries.items()}
    n = q.shape[0]
    result = {k: np.empty((n, 2)) for k in queries}
    with np.load(reference / 'readout.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], roles['ids'])
        for k in queries:
            np.testing.assert_array_equal(work[k], z['cost_Hybrid' if k in 'AB' else 'cost_Paired'])
        print('Heads and work verified', flush=True)
        for i in range(0, n, 16):
            sl = slice(i, i + 16)
            words = (lq[sl].astype(float) @ lt).toarray() * scale[sl, None]
            for k, x in queries.items():
                values = (x[sl] @ dt).toarray() + words
                for j, gold in enumerate(roles['gold'][sl]):
                    result[k][i + j] = metric(values[j], gold)[0, :2]
            if i + len(words) in (32, 256, 1024, n):
                print('Replay', i + len(words), flush=True)
        for k, name in [('A', 'Hybrid'), ('D', 'Paired')]:
            np.testing.assert_array_equal(result[k], z[name])
    report = analyze(roles, result)
    path = out / 'replay.npz'
    with path.open('xb') as f:
        np.savez(f, ids=roles['ids'], **result)
    summary = dict(dominant=classify(report['ordinary']), queries=n, documents=d.shape[0])
    return dict(parent=READOUT, summary=summary, table=table(roles, result), delta=report,
                effects=table(roles, decompose(result)), files={path.name: digest(path)})


if __name__ == '__main__':
    run('L2.53-replay', experiment, gpu=True)
