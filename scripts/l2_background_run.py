"""L2.44 cross-fitted conditional choice under exact or local competition."""

import json
import time

import numpy as np
import torch

from l1_encode import check, digest
from l2_background import (SEED, Dot, Head, csr, fold_z, objective,
                           pack_weights, temperature)
from l2_background_data import assemble, grade, matrix
from l2_channel_account import bootstrap
from l2_fiqa_run import CODE, parent, run, save
from l2_keepprice import FIELD
from l2_marginal_run import SOURCE

BASES = ('Anchor', 'Q64', 'Full')
MEDIATORS = {'Global': ('Local', 'Shuffled'), 'Distilled': ('Global', 'Blank')}


def contract():
    pins = json.loads((CODE / 'l2_background_pins.json').read_text())
    _, t = parent('t4201', pins['teacher'])
    _, v = parent('v4201', pins['verifier'])
    check(v['teacher'] == pins['teacher'] and t['summary']['passed'] == pins['passed'], 'Gate')
    check(v['summary']['verified'] and v['summary']['passed'] == pins['passed'], 'Review')
    return pins


def on_device(data, device):
    result = {}
    for k, value in data.items():
        x = torch.as_tensor(value, device=device)
        result[k] = x.float() if x.is_floating_point() else x
    return result


def compare_losses(data, sl, docs, dual, packed, direct, temp):
    """Independent CPU choice probabilities and derivatives at initial weights."""
    def cpu(k):
        return data[k][sl].cpu().numpy()

    gold, valid = cpu('gold'), cpu('valid')
    pool, mask = cpu('frontier'), cpu('mask')
    t = temp.cpu().numpy().astype(float)[:, None]
    maxima = {}
    for local in (False, True):
        x = packed.detach().requires_grad_(True)
        loss = objective(Dot.apply(x, *dual), temp, data['gold'][sl], data['valid'][sl],
                         data['frontier'][sl], data['mask'][sl], local=local)
        grad, = torch.autograd.grad(loss, x)
        p = np.zeros_like(direct)
        entropy = []
        for i, row in enumerate(direct / t):
            pos = gold[i, valid[i]]
            eligible = np.union1d(pos, pool[i, mask[i]]) if local else np.arange(len(row))
            scores = row[eligible]
            probs = np.exp(scores - scores.max())
            entropy.append(np.log(probs.sum()) + scores.max() - row[pos].mean())
            p[i, eligible] = probs / probs.sum()
            p[i, pos] -= 1. / len(pos)
        expected = (docs.T.astype(float) @ (p / (len(p) * t)).T).T
        np.testing.assert_allclose(float(loss.detach()), np.mean(entropy), rtol=2.e-5, atol=2.e-5)
        diff = grad.cpu().numpy() - expected
        np.testing.assert_allclose(diff, 0., atol=5.e-5 + 2.e-5 * float(np.max(np.abs(expected))))
        maxima['local' if local else 'global'] = float(np.max(np.abs(diff)))
    return maxima


def certify(data, docs, dual):
    """Smoke both orientations separately before subjects or labels can train."""
    cols, base = data['cols'], data['base']
    results = {}
    scales = []
    for lo in range(0, len(cols), 32):
        sl = slice(lo, lo + 32)
        w = torch.where(data['semantic'][sl], base[sl], .5 * base[sl])
        packed = pack_weights(cols[sl], w, docs.shape[1])
        scores = Dot.apply(packed, *dual)
        scales.append(temperature(scores))
        if lo < 256:
            reference = matrix(cols[sl].cpu().numpy(), w.cpu().numpy(), docs.shape[1])
            direct = (reference @ docs.T).toarray()
            residual = scores.cpu().numpy() - direct
            np.testing.assert_allclose(scores.cpu().numpy(), direct, rtol=2.e-5, atol=2.e-6)
            errors = compare_losses(data, sl, docs, dual, packed, direct, scales[-1])
            for key, value in errors.items():
                results[key] = max(results.get(key, 0.), value)
            results['max_score'] = max(results.get('max_score', 0.), float(np.abs(residual).max()))
        if lo == 0:
            # Check an arbitrary cotangent, independently of the training loss.
            rng = np.random.default_rng(SEED)
            vec = rng.standard_normal(direct.shape, dtype=np.float32) / 256.
            fp = packed.detach().requires_grad_(True)
            fwd = Dot.apply(fp, *dual)
            grad, = torch.autograd.grad(fwd, fp, torch.as_tensor(vec, device=fp.device))
            cpu = (docs.T.astype(float) @ vec.T.astype(float)).T
            np.testing.assert_allclose(grad.cpu().numpy(), cpu, rtol=1.e-4, atol=5.e-5)
            results.update(max_score=float(np.abs(residual).max()),
                           max_grad=float(np.abs(grad.cpu().numpy() - cpu).max()))
        if lo + 32 in (32, 256):
            t = torch.cat(scales)
            check(torch.isfinite(t).all() and (t > 0).all(), 'Smoke')
            print('Score preflight', len(t), results, flush=True)
    temp = torch.cat(scales)
    check(torch.isfinite(temp).all() and (temp > 0).all(), 'Frozen scale')
    results['temperature'] = np.percentile(temp.cpu().numpy(), [0, 50, 100]).tolist()
    return temp, results


def predict(net, data, norm, perm, b):
    tokens = data['hidden'][perm[b]]
    return net(norm[b], tokens, data['base'][b], data['semantic'][b])


def fit_fold(arm, fold, data, folds, dual, temp, epochs=5):
    device = temp.device
    rng = np.random.default_rng(SEED + fold)
    train = np.flatnonzero(folds != fold)
    held = np.flatnonzero(folds == fold)
    check(len(held) and len(train), 'Empty fold')
    norm, center, scale = fold_z(data['stats'], data['active'], torch.as_tensor(train, device=device))
    torch.manual_seed(SEED)
    net = Head().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    perm = data['shuffled' if arm == 'Shuffled' else 'order']
    trace = []
    for _ in range(epochs):
        order = rng.permutation(train)
        total = torch.zeros((), device=device)
        for i in range(0, len(order), 64):
            b = torch.as_tensor(order[i:i + 64], device=device)
            opt.zero_grad(set_to_none=True)
            w = predict(net, data, norm, perm, b)
            packed = pack_weights(data['cols'][b], w, dual[0].shape[1])
            scores = Dot.apply(packed, *dual)
            loss = objective(scores, temp[b], data['gold'][b], data['valid'][b],
                             data['frontier'][b], data['mask'][b], local=arm == 'Local',
                             teacher=data[arm][b] if arm in ('Distilled', 'Blank') else None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(b)
        trace.append(float(total / len(order)))
    check(np.isfinite(trace).all(), 'Loss')
    with torch.no_grad():
        rows = [predict(net, data, norm, perm, j) for j in torch.as_tensor(held, device=device).split(64)]
    state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    state.update(center=center.cpu().numpy(), scale=scale.cpu().numpy())
    return held, torch.cat(rows).cpu().numpy(), trace, state


def checks(delta, arms):
    status = {}
    for arm in arms:
        effect = [delta[arm + '-' + k] for k in BASES]
        gain = all(v['ndcg']['mean'] >= .005 and v['ndcg']['ci'][0] > 0 for v in effect)
        keep = all(v['recall']['ci'][0] >= -.002 for v in effect)
        status[arm] = dict(gain=gain, retention=keep, eligible=gain and keep)
    mechanism = {k + '-' + v: delta[k + '-' + v]['ndcg']['ci'][0] > 0
                 for k in MEDIATORS if k in arms for v in MEDIATORS[k]}
    return status, mechanism


def experiment(out):
    from l12_witness import idle

    pins = contract()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher = pins['teacher'] if pins['passed'] else None
    raw, docs, gold, results, ids, comp, folds, work = assemble(pins['alignment'], teacher)
    print('FIT', docs.shape, docs.nnz, len(ids), flush=True)
    idle()
    dual = [csr(x, 'cuda') for x in (docs, docs.T)]
    data = on_device(raw, 'cuda')
    temp, parity = certify(data, docs, dual)
    arms = ['Local', 'Global', 'Shuffled']
    if teacher:
        arms.extend(['Distilled', 'Blank'])
    files, traces, times = {}, {}, {}
    for arm in arms:
        start = time.monotonic()
        pred = np.zeros_like(raw['base'], dtype=np.float32)
        seen = np.zeros(len(ids), dtype=int)
        traces[arm] = []
        for fold in range(5):
            held, w, curve, state = fit_fold(arm, fold, data, folds, dual, temp)
            pred[held] = w
            seen[held] += 1
            traces[arm].append(curve)
            path = out / f'{arm}-{fold}.npz'
            with path.open('xb') as f:
                np.savez(f, held=held, prediction=w, **state)
            files[path.name] = digest(path)
            print('Training', arm, fold, len(held), curve[0], curve[-1], flush=True)
        check((seen == 1).all() and np.isfinite(pred).all() and np.array_equal(pred > 0, raw['active']),
              'Cross-fitting')
        sem = raw['semantic']
        np.testing.assert_allclose((pred * sem).sum(1), (raw['base'] * sem).sum(1), rtol=2.e-6)
        times[arm] = time.monotonic() - start
    files['freeze.json'] = save(out / 'freeze.json', dict(pins=pins, files=files, parity=parity))
    # No cross-fit outcome is used to choose an epoch or modify a later arm.
    for arm in arms:
        weights = np.zeros_like(raw['base'], dtype=np.float32)
        for fold in range(5):
            path = out / f'{arm}-{fold}.npz'
            check(digest(path) == files[path.name], 'Freeze')
            with np.load(path, allow_pickle=False) as z:
                check(np.array_equal(z['held'], np.flatnonzero(folds == fold)), 'Folds')
                weights[z['held']] = z['prediction']
        results[arm] = grade(matrix(raw['cols'], weights, docs.shape[1]), docs, gold)
    path = out / 'oof.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, components=comp, folds=folds, work=work, **results)
    files[path.name] = digest(path)
    table = {k: dict(zip(FIELD, v.mean(0).tolist(), strict=True)) for k, v in results.items()}
    contrasts = {a + '-' + b: results[a] - results[b] for a in arms
                 for b in (*BASES, 'All', 'Initial', *MEDIATORS.get(a, ()))}
    delta = bootstrap(contrasts, comp)
    status, mechanism = checks(delta, arms)
    summary = dict(queries=len(ids), documents=docs.shape[0], components=len(np.unique(comp)),
                   eligibility=status, mechanism=mechanism, visits=float(work.mean()),
                   p95=float(np.percentile(work, 95)), peak=torch.cuda.max_memory_allocated())
    return dict(source=SOURCE, pins=pins, initialization=SEED, files=files, summary=summary,
                parity=parity, fit_seconds=times, table=table, delta=delta, trace=traces)


if __name__ == '__main__':
    run('L2.44b-background', experiment, gpu=True)
