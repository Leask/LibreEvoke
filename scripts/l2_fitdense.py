"""Reconstruct the pinned PPLX document rows and score only FiQA FIT."""

import json
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_channel_account import bootstrap
from l2_fiqa import SEED, source
from l2_fiqa_run import OLD, parent, run
from l2_frontier import ROUTE
from l2_keepprice import FIELD
from l2_keepprice_run import MARGINAL
from l2_marginal import MASS, TOP, scale
from l2_marginal_run import SOURCE

DEPENDENCIES = {
    'l1_delta': '2ce8ceb9e67f2581686b4bc4facffa8153474923c72d351241611a6b13c10e53',
    'l1_rank': '5b4a28c618de6840e08e3fdf5ba0eda6807c6b29aca006c2c81975245509f96c',
    'ng85_data': '053973cb91060a335275426b55d700c05e0676c8fc177719dfc20a0d6b64dc62',
    'ng88_math': '6035105831aa39969ab48b8403f9f41f7376206a3361b7d8fb913a1b92308def',
}
MANIFEST = 'ba9bd659611f666ef4e0b641051cc911947ab9d6fa2983e75d7cc1aa16dabe60'
IDENTITY = '42a7ed1b684ed33260f94bc0c676a5180c6980f14c0f3b2eff82df1f1d60dc01'
COMPLETE = '35b787a851dfcbcc0d6e72ca677249b27ca07de9a5cc7386cf1bde590ef2a5eb'
LIGHTON = '0660920d3ce356573f29c1a438214d8cc88cc516b2bf44ca904f3d68a7c2cb87'


def validate(x, rows):
    check(x.shape == (rows, 1024) and x.dtype == np.float32
          and np.isfinite(x).all()
          and np.allclose(np.linalg.norm(x, axis=1), 1., rtol=0., atol=2.e-5),
          'Dense shape or norm')


def replace_tail(base, changed, replacements, tail):
    check(len(changed) == len(replacements) == len(tail) > 0
          and changed[0] >= 0 and changed[-1] < len(base)
          and np.all(np.diff(changed) > 0)
          and np.array_equal(replacements, np.arange(len(tail)) + replacements[0]),
          'Document mapping')
    base[changed] = tail
    return base


def documents(changed, new):
    from l1_delta import dense_reference

    for module, pin in DEPENDENCIES.items():
        check(digest(Path(sys.modules[module].__file__)) == pin, module)
    path = OLD / 'input'
    check(digest(path / 'NG-0088/full-background-v1/inputs.json') == MANIFEST, 'Manifest')
    x = dense_reference(path, 'document')
    check(x.shape == (290609, 1024), 'Corpus')
    d = np.array(x[233009:], copy=True)
    folder = OLD / 'run/delta-v1/dense'
    parts = folder / 'complete.json'
    check(digest(folder / 'identity.json') == IDENTITY and digest(parts) == COMPLETE, 'Delta')
    blocks, offset = [], 0
    for part in json.loads(parts.read_text())['document']:
        check(part['file'] == f'document-{offset:06d}.npy', 'Shard')
        if offset + part['rows'] > new[0]:
            f = folder / part['file']
            check(digest(f) == part['sha256'], 'Delta document digest')
            block = np.load(f, allow_pickle=False)
            validate(block, part['rows'])
            blocks.append(block[max(0, new[0] - offset):])
        offset += part['rows']
    check(offset == 25698 and new[-1] == offset - 1, 'Coverage')
    replace_tail(d, changed, new, np.vstack(blocks))
    validate(d, 57600)
    return d


def exposure(qs, listed):
    def key(s):
        return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())

    raw = set(listed)
    norm = set(map(key, raw))
    return dict(listed=len(listed), questions=len(qs), exact=sum(s in raw for s in qs),
                normalized=sum(key(s) in norm for s in qs))


def dense_metric(x, positives):
    """Ties on all scores, even where a posting-based engine would be silent."""
    check(x.ndim == 1 and len(positives) and np.isfinite(x).all(), 'Scores')
    gain, hits = 0., 0.
    for target in x[positives]:
        a = np.count_nonzero(x > target)
        b = a + np.count_nonzero(x == target)
        gain += (MASS[min(b, 10)] - MASS[min(a, 10)]) / (b - a)
        hits += (min(b, TOP) - min(a, TOP)) / (b - a)
    return gain / MASS[min(len(positives), 10)], hits / len(positives)


def queries(texts, docs, d, changed):
    import torch
    import l12_witness as witness
    from l1_delta import load_dense
    from l2_fiqa_run import PINS

    check(digest(Path(witness.__file__)) == PINS['l12_witness'], 'Idle helper')
    witness.idle()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    _, encode = load_dense(OLD / 'input')
    sample = np.r_[np.setdiff1d(np.arange(len(d)), changed)[:8], changed[:8]]
    probe = np.vstack([encode([docs[i]]) for i in sample])
    validate(probe, 16)
    replay = float(np.min((probe * d[sample]).sum(axis=1)))
    check(replay >= .999, 'Inconsistent documents')
    blocks, times = [], {}
    start = time.monotonic()
    for n in (32, 256, len(texts)):
        for i in range(len(blocks) * 8, n, 8):
            v = encode(texts[i:min(n, i + 8)])
            validate(v, min(8, n - i))
            blocks.append(v)
        times[n] = time.monotonic() - start
        print('Encoded FIT', n, times[n], flush=True)
    q = np.vstack(blocks)
    validate(q, len(texts))
    return q, dict(min_replay=replay, seconds=times, peak_bytes=torch.cuda.max_memory_allocated())


def assess(q, d, positives, lq, ld, ids, lexical_scale):
    import torch

    q_gpu = torch.as_tensor(q, device='cuda')
    d_gpu = torch.as_tensor(d, device='cuda')
    rounded = d_gpu.half().float()
    top = torch.cat([torch.topk(block @ d_gpu.T, 10).values for block in q_gpu.split(32)])
    rms = float(top.double().square().mean().sqrt().item())
    check(lexical_scale > 0 and rms > 0, 'Scale')
    alpha = .1 * rms / lexical_scale
    values = {'PPLX': [], 'Rounded': [], 'Mixed': []}
    for i in range(0, len(ids), 32):
        sl = slice(i, i + 32)
        dense = (q_gpu[sl] @ d_gpu.T).cpu().numpy()
        compact = (q_gpu[sl] @ rounded.T).cpu().numpy()
        words = (lq[ids[sl]].astype(float) @ ld.T).toarray()
        if i % 512 == 0:
            rows = np.arange(0, len(d), 37)
            ref = d[rows].astype(float) @ q[i].astype(float)
            np.testing.assert_allclose(dense[0, rows], ref, atol=2.e-6, rtol=0.)
        for j, k in enumerate(ids[sl]):
            for name, scores in zip(values, (dense[j], compact[j], dense[j] + alpha * words[j]), strict=True):
                values[name].append(dense_metric(scores, positives[k]))
    return {k: np.array(v) for k, v in values.items()}, rms, alpha


def experiment(out):
    import pyarrow.parquet as pq

    folder, _ = parent('f3901', SOURCE)
    root, b = parent('b4101', ROUTE)
    _, m = parent('m3901', MARGINAL)
    check(b['marginal'] == MARGINAL and m['source'] == b['source'] == SOURCE, 'References')
    qs, pos, docs, comp, held, changed, new = source(OLD)
    ids = np.flatnonzero(~held)
    check(len(ids) == 3096 and len(np.unique(comp[ids])) == 3095, 'Split')
    fit = [qs[i] for i in ids]
    keys = {'Anchor': 'None', 'Q64': 'Complete', 'All': 'All'}
    with np.load(root / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']), 'FIT identity')
        results = {k: z[v] for k, v in keys.items()}
    path = OLD / 'run/lighton-queries/fiqa_en-00000-of-00001.parquet'
    check(digest(path) == LIGHTON, 'Public query list')
    listed = pq.read_table(path, columns=['query'], use_threads=False)['query'].to_pylist()
    seen = exposure(fit, listed)
    lq = sparse.load_npz(folder / 'lq.npz')
    ld = sparse.load_npz(folder / 'ld.npz').tocsc()
    lex = scale(lq, ld, ids)
    check(abs(lex - m['lexical_scale']) < 1.e-10, 'Lexical scale')
    d = documents(changed, new)
    q, stats = queries(fit, docs, d, changed)
    ranked, rms, alpha = assess(q, d, pos, lq, ld, ids, lex)
    results.update(ranked)
    contrasts = {k: results[k] - results['PPLX'] for k in results if k != 'PPLX'}
    contrasts['Anchor-Mixed'] = results['Anchor'] - results['Mixed']
    delta = bootstrap(contrasts, comp[ids])
    table = {k: dict(zip(FIELD, v.mean(0).tolist(), strict=True)) for k, v in results.items()}
    path = out / 'fit.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, q=q, **results)
    summary = dict(queries=len(ids), documents=len(d), patched=len(changed),
                   fp32_bytes=d.nbytes, fp16_bytes=d.size * 2, seen=seen)
    return dict(source=SOURCE, marginal=MARGINAL, route=ROUTE, files={path.name: digest(path)},
                dependencies=DEPENDENCIES, manifest=MANIFEST, identity=IDENTITY, complete=COMPLETE,
                public_list=LIGHTON, replay=stats, table=table, delta=delta, summary=summary,
                rms=rms, lexical_scale=lex, alpha=alpha)


if __name__ == '__main__':
    run('L2.43a-fit-dense', experiment, gpu=True)
