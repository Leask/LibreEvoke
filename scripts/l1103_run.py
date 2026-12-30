"""Attach peak-token evidence to the locked L1.99 atom inventory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l123_run import prepare
from l126_witness import texts
from l162_run import study
from l1100_run import reserve
from l1103_origins import check_rows, trace

PARENT = 'f07b8d4c5e314fb3e58a11c9df3353a8ea7446013f22d043410d8c8fe8c4094c'
SOURCE = 'fd34d526a83145dd729f2667d3e49b296eaf6ddeb7f4bd5dc6fd5577eabaf551'


def config():
    files = ['l1-103-origins.md', 'l1103_origins.py', 'l1103_run.py', 'test_l1103.py']
    check(digest(Path('../decision-v1102/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../reserveq-v199/results/fit.json')) == SOURCE, 'Reserve')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, source=SOURCE, model=SPEC['sha256'])


@torch.inference_mode()
def extract(ids, raw, selected, slots, weight):
    idle()
    model, tok = load_model()
    torch.backends.cuda.matmul.allow_tf32 = False
    prefix = model.settings['prompts']['query']
    gate = model.head.gate_relu_phi.float().cpu().numpy().ravel()
    order = np.argsort([len(raw[i]) for i in ids], kind='stable')
    chunk = []
    result = {}
    errors = np.zeros(2)
    forwarded = 0

    def capture(_, args, output):
        v, k = output.topk(model.settings['token_k'], dim=-1)
        chunk.append((args[0].half(), k.int(), v.float()))

    keep = np.zeros(len(ids), dtype=bool)
    keep[selected] = True
    handle = model.head.register_forward_hook(capture)
    try:
        for start in range(0, len(ids), 16):
            batch = order[start:start + 16]
            if not keep[batch].any():
                continue
            forwarded += len(batch)
            tokens = tok([prefix + raw[ids[i]] for i in batch], padding=True,
                         truncation=False, return_tensors='pt').to('cuda')
            chunk.clear()
            output = model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
                           task='query', max_active_dims=128)['sentence_embedding']
            h, ix, values = [torch.cat(x).cpu().numpy() for x in zip(*chunk, strict=True)]
            sizes = tokens.attention_mask.sum(1).cpu().numpy()
            check(len(h) == sizes.sum(), 'Mask')
            for i, hi, size, y in zip(batch, sizes.cumsum(), sizes, output.cpu().numpy(), strict=True):
                if not keep[i]:
                    continue
                sl = slice(hi - size, hi)
                use = weight[i] > 0.
                cols = slots[i, use]
                check(np.count_nonzero(y) == len(cols), 'Support')
                loc, stats = trace(cols, ix[sl], values[sl], gate, y)
                check(np.array_equal(y[cols[64:]], weight[i, use][64:]), 'Reserve value')
                delta = np.abs(y[cols[:64]].astype(float) - weight[i, :64])
                errors += [np.count_nonzero(delta), delta.sum()]
                unique, inverse = np.unique(loc, return_inverse=True)
                result[i] = (inverse, stats, h[sl][unique])
    finally:
        handle.remove()
    return result, errors, forwarded


def run(small, mode):
    db = prepare()
    q, _, keys, _, _, _, _ = study(db)
    orig, raw, _ = texts(db)
    ids = np.unique(orig[:, 0])
    extra, value = reserve(ids)
    slots = np.column_stack((q.indices.reshape(-1, 64), extra))
    weight = np.column_stack((q.data.reshape(-1, 64), value))
    selected = np.unique(keys[db['block'] == 1, 0]) if small else np.arange(len(ids))
    check(np.array_equal(ids[keys[:, 0]], orig[:, 0]), 'Query mapping')
    data, errors, forwarded = extract(ids, raw, selected, slots, weight)
    slots, weight, ids = slots[selected], weight[selected], ids[selected]
    error = float(errors[1] / weight[:, :64].astype(float).sum())
    check(error <= .001, 'Original mass')
    origin = np.full(slots.shape, -1, dtype=np.int32)
    stats = np.zeros((*slots.shape, 5), dtype=np.float32)
    vectors, owners = [], []
    offset = 0
    for j, i in enumerate(selected):
        loc, x, states = data[i]
        n = len(loc)
        origin[j, :n] = loc + offset
        stats[j, :n] = x
        vectors.append(states)
        owners.extend([j] * len(states))
        offset += len(states)
    h = np.vstack(vectors)
    owners = np.asarray(owners, dtype=np.int32)
    novel = check_rows(selected, ids, slots, weight, origin, owners, h)
    if not small:
        with np.load(DATA / 'smoke-query.npz', allow_pickle=False) as z:
            j = np.searchsorted(ids, z['ids'])
            for k, x in [('slots', slots), ('weight', weight), ('stats', stats)]:
                check(np.array_equal(x[j], z[k]), 'Smoke ' + k)
            here, there = origin[j], z['origin']
            use = there >= 0
            check(np.array_equal(h[here[use]], z['h'][there[use]]), 'Smoke token')
    path = DATA / (mode + '-query.npz')
    with path.open('xb') as f:
        np.savez(f, ids=ids, slots=slots, weight=weight, origin=origin, stats=stats, h=h, owners=owners)
    info = dict(queries=len(ids), forwarded=forwarded, tokens=len(h), novel=novel,
                changed=int(errors[0]), relative=error, sha=digest(path), size=path.stat().st_size)
    for name, sl in [('original', slice(0, 64)), ('reserve', slice(64, None))]:
        x = stats[:, sl][weight[:, sl] > 0.]
        info[name] = dict(n=len(x), tied=int(x[:, 4].sum()), multi=int((x[:, 2] > .7).sum()))
    print(info, flush=True)
    return dict(features=dict(query=info), peak=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists() and not list(DATA.glob(mode + '-*.npz')), 'Existing data')
    setup = config()
    if mode == 'fit':
        sm = receipt('smoke')
        check(sm['config'] == setup, 'Smoke mismatch')
        for role, info in sm['features'].items():
            check(info['sha'] == digest(DATA / ('smoke-' + role + '.npz')), 'Smoke integrity')
    bind(dest, dict(config=setup, **run(mode == 'smoke', mode)))


if __name__ == '__main__':
    main()
