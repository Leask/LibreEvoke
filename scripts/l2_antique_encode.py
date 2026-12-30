"""Immutable TRAIN-side compact SlideOn encodings, no relevance inputs."""

from contextlib import chdir
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import MODELS, check, digest
from l11_metrics import cut, unit
from l2_antique import DOC, QUERY, texts
from l2_fiqa_run import OLD, PINS, cos, parent, run, save

SOURCE = '12164e1393e8388ff67f03f1355b62f7c201d9b18d3cd37469e48f847bc429d2'
LIMIT = 512
BUDGET = {'query': 64, 'document': 192}


def batches(lengths, cap=8192, limit=128):
    order = np.argsort(lengths, kind='stable')
    start = 0
    while start < len(order):
        end = start + 1
        check(0 < lengths[order[start]] <= cap, 'Length')
        while end < len(order) and end - start < limit and lengths[order[end]] * (end - start + 1) <= cap:
            end += 1
        yield order[start:end]
        start = end


def extract(model, inputs, role):
    import torch

    mask = inputs.attention_mask.bool()
    if role == 'document' and model.config.skip_token_ids:
        mask = mask & ~torch.isin(inputs.input_ids, torch.tensor(model.config.skip_token_ids, device='cuda'))
    states = []
    handle = model.head.register_forward_pre_hook(lambda _, args: states.append(args[0]))
    try:
        y = model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, task=role)
    finally:
        handle.remove()
    count = mask.sum(1)
    x = torch.cat(states).float()
    pooled = x.new_zeros((*mask.shape, x.shape[-1]))
    pooled[mask] = x
    pooled = torch.nn.functional.normalize(pooled.sum(1) / count[:, None], dim=1)
    values = y['sentence_embedding']
    # Move only active entries. CPU cut fixes ties at the hard budget.
    r, c = values.nonzero(as_tuple=True)
    data = values[r, c].float().cpu().numpy()
    csr = sparse.csr_matrix((data, (r.cpu().numpy(), c.cpu().numpy())), shape=tuple(values.shape))
    return cut(csr, BUDGET[role]), pooled.half().cpu().numpy()


def block(model, tok, rows, role):
    prefix = model.settings['prompts'][role]
    raw = [prefix + s for s in rows]
    lengths = np.array(list(map(len, tok(raw, truncation=False, padding=False).input_ids)))
    matrix, pool, order = [], [], []
    for at in batches(np.minimum(lengths, LIMIT)):
        inputs = tok([raw[i] for i in at], padding=True, truncation=True,
                     max_length=LIMIT, return_tensors='pt').to('cuda')
        check(inputs.input_ids.numel() <= 8192, 'Memory')
        v, x = extract(model, inputs, role)
        matrix.append(v)
        pool.append(x)
        order.extend(at)
    inv = np.argsort(order)
    return sparse.vstack(matrix, format='csr')[inv], np.vstack(pool)[inv], lengths


def validate(x, pool, lengths, role):
    n = len(lengths)
    check(x.shape == (n, 32768) and pool.shape == (n, 768) and (lengths > 0).all(), 'Shape')
    check(x.has_canonical_format and np.isfinite(x.data).all() and x.data.min() > 0, 'Sparse')
    check(0 < np.diff(x.indptr).min() and np.diff(x.indptr).max() <= BUDGET[role], 'Budget')
    check(np.array_equal(x.data.astype('f2'), x.data), 'FP16')
    check(np.max(np.abs(np.linalg.norm(pool.astype(float), axis=1) - 1.)) < .001, 'Pool')


def replay(model, tok, rows, role, x, pool, lengths):
    from l12_witness import capture

    idx = np.flatnonzero(lengths <= LIMIT)[:2]
    check(len(idx) == 2, 'Replay length')
    raw = [capture(model, tok, [rows[i]], role) for i in idx]
    original = cut(sparse.vstack([r[0] for r in raw]), BUDGET[role])
    similarity = cos(original, x[idx])
    pooled = unit(np.vstack([r[2] for r in raw]).astype(float))
    witness = float((pooled * unit(pool[idx].astype(float))).sum(1).min())
    print('Replay', role, similarity, witness, flush=True)
    check(min(similarity, witness) >= .98, 'Reference mismatch')
    return dict(sparse=similarity, mean=witness)


def bounds(n):
    return [0, 32, 256, *range(4096, n, 4096), n]


def read_shard(path):
    with np.load(path, allow_pickle=False) as z:
        x = sparse.csr_matrix((z['data'].astype('f4'), z['indices'], z['indptr']), shape=tuple(z['shape']))
        return int(z['start']), x, z['mean'], z['lengths']


def encode(out, files, model, tok, rows, role):
    ticks = bounds(len(rows))
    nnz, overflow, tokens = 0, 0, 0
    begin = time.monotonic()
    for a, b in zip(ticks[:-1], ticks[1:], strict=True):
        x, mean, lengths = block(model, tok, rows[a:b], role)
        validate(x, mean, lengths, role)
        if not a:
            witness = replay(model, tok, rows[:b], role, x, mean, lengths)
        path = out / f'{role}-{a:06d}.npz'
        with path.open('xb') as f:
            np.savez(f, data=x.data.astype('f2'), indices=x.indices, indptr=x.indptr,
                     shape=x.shape, start=a, mean=mean, lengths=lengths)
        files[path.name] = digest(path)
        start, v, h, size = read_shard(path)
        check(start == a and (x != v).nnz == 0 and np.array_equal(h, mean)
              and np.array_equal(size, lengths), 'Round trip')
        save(out / f'{role}-{a:06d}.json', dict(start=a, stop=b, sha=files[path.name], parent=SOURCE))
        nnz += x.nnz
        overflow += int((lengths > LIMIT).sum())
        tokens += int(np.minimum(lengths, LIMIT).sum())
        if b <= 4096 or b % 32768 == 0 or b == len(rows):
            print(role, b, 'tokens', tokens, 'seconds', round(time.monotonic() - begin, 1), flush=True)
    return dict(n=len(rows), tokens=tokens, truncated=overflow, nnz=nnz,
                witness=witness, seconds=time.monotonic() - begin)


def experiment(out):
    import torch
    import l12_witness as witness

    base, r = parent('j6401', SOURCE)
    check(r['summary']['ready'] and digest(Path(witness.__file__)) == PINS['l12_witness'], 'Origin')
    roles = json.loads((base / 'roles.json').read_text())['sets']
    docs, queries = texts(base / DOC), texts(base / QUERY)
    questions = [queries[i] for i in roles['fit'] + roles['readout']]
    check(len(docs) == 403666 and len(questions) == 1940, 'Corpus')
    witness.idle()
    torch.set_num_threads(1)
    torch.manual_seed(26401)
    torch.backends.cuda.matmul.allow_tf32 = False
    with chdir(OLD / 'code'):
        model, tok = witness.load_model()
    files = {}
    with torch.no_grad():
        q = encode(out, files, model, tok, questions, 'query')
        d = encode(out, files, model, tok, list(docs.values()), 'document')
    check(all(digest(out / name) == h for name, h in files.items()), 'Seal')
    return dict(parent=SOURCE, files=files, model=MODELS['slideon'], query=q, document=d,
                summary=dict(q=q['n'], docs=d['n'], peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    run('L2.64b-answer-encoding', experiment, gpu=True)
