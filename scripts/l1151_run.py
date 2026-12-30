"""Capture pre-head FIT tokens with a live zero-intervention check."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l123_run import prepare
from l126_witness import texts
from l127_router import match
from l153_run import identity
from l154_run import data
from l169_run import CONTROL as PEAK
from l1151_prehead import compare, replay, truncate

INPUTS = {
    'bilinear-v1150': 'c9c5b9109d3acf731cad1ef00ba930a8902610526df7cfd6a48aa4e40ad1d54f',
    'reserveq-v199': 'fd34d526a83145dd729f2667d3e49b296eaf6ddeb7f4bd5dc6fd5577eabaf551',
    'basis-v167': PEAK,
}


def config():
    files = ['l1-151-prehead.md', 'l1151_prehead.py', 'l1151_run.py', 'test_l1151.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], batch=16)


def capture(model, tok, records, pilot):
    prefix = model.settings['prompts']['query']
    data = tok([prefix + s for s in records], truncation=False,
               padding=True, return_tensors='pt').to('cuda')
    mask = data.attention_mask.bool()
    owners = torch.where(mask)[0]
    chunks = []
    hook = model.head.register_forward_pre_hook(lambda _, args: chunks.append(args[0].detach()))
    try:
        with torch.no_grad():
            live = model(input_ids=data.input_ids, attention_mask=data.attention_mask,
                         task='query')['sentence_embedding']
    finally:
        hook.remove()
    h = torch.cat(chunks)
    check(len(owners) == len(h) and torch.equal(h.half().float(), h), 'Head capture')
    packed = h.half().cpu().numpy()
    x = torch.tensor(packed, device='cuda', dtype=torch.float32)
    with torch.no_grad():
        raw = replay(model.head, model.settings, x, owners, len(records))
        check(torch.equal(live, raw), 'Live replay')
        check(identity(truncate(live)) == identity(truncate(raw)), 'Cut replay')
    grad = 0.
    if pilot:
        delta = torch.zeros_like(x, requires_grad=True)
        zero = replay(model.head, model.settings, x + delta, owners, len(records))
        check(torch.equal(zero, live), 'Zero intervention')
        loss = zero.square().mean()
        dx, = torch.autograd.grad(loss, (delta,))
        grad = float(torch.linalg.vector_norm(dx))
        check(np.isfinite(grad) and grad > 0., 'No head gradient')
    return truncate(raw), packed, owners.cpu().numpy(), grad


def run(small):
    idle()
    db = prepare()
    q, d, _, keys = data(db)
    raw, text, _ = texts(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    check(np.array_equal(ids[keys[:, 0]], raw[:, 0]), 'Query identity')
    q = q[ids]
    order = np.argsort([len(text[i]) for i in ids], kind='stable')
    if small:
        order = order[:16]
    df = np.bincount(d.indices, minlength=d.shape[1])
    idle()
    model, tok = load_model()
    model.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    encoded, states, owners, history = [], [], [], {}
    for start in range(0, len(order), 16):
        ix = order[start:start + 16]
        result, h, own, grad = capture(model, tok, [text[ids[i]] for i in ix], start == 0)
        encoded.append(result)
        states.append(h)
        owners.append(ix[own])
        if start == 0:
            history['1'] = dict(original=identity(q[ix]), new=identity(result),
                                tokens=len(h), grad=grad, effect=compare(q[ix], result, df))
            if not small:
                pilot = receipt('smoke')['scores']['history']['1']
                check(history['1'] == pilot, 'First batch drift')
    x = sparse.vstack(encoded, format='csr')
    stats = compare(q[order], x, df)
    take = np.isin(keys[:, 0], order)
    pairs = keys[take].copy()
    remap = np.full(len(ids), -1)
    remap[order] = np.arange(len(order))
    pairs[:, 0] = remap[pairs[:, 0]]
    delta = abs(match(x, d, pairs) - db['sem'][take])
    ok = stats['changed'] == stats['traffic_changes'] == 0 and delta.max() < 1.e-12
    settings = {k: model.settings.get(k)
                for k in ('query_max_active_dims', 'token_k', 'head_chunk_size')}
    out = dict(history=history, effect=stats, keys=len(pairs), passed=bool(ok),
               maxerr=float(delta.max()), drift=int((delta > 1.e-12).sum()),
               tokens=sum(len(t) for t in owners), settings=settings,
               peak=int(torch.cuda.max_memory_allocated()))
    if not small:
        restored = x[np.argsort(order)]
        out.update(original=identity(q), new=identity(restored))
        path = DATA / 'tokens.npz'
        with path.open('xb') as f:
            np.savez(f, h=np.concatenate(states), owner=np.concatenate(owners), ids=ids,
                     order=order, sizes=np.array([len(v) for v in owners]),
                     ptr=restored.indptr, col=restored.indices, values=restored.data)
        out['tokens_sha'] = digest(path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    if mode == 'fit':
        check(scores['history']['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, scores['passed'])


if __name__ == '__main__':
    main()
