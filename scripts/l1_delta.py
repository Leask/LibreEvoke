"""L1.0 original-input evaluation: encode only changed texts, score all rows."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy import sparse

from l1_encode import MODELS, SHARD, bind, digest, load_encoder, shard, write_json
from l1_rank import (DATA, N, OLD, calibrate, encoded, panels, rank_sparse,
                     summarize)
from ng85_data import read, require
from ng88_math import check_rank, normalize, ranked, score

PPLX = {
    'modeling.py': 'baf57b645c7ca3f9e2bd57bd0de82c540c7b455665f1b0ef5ee2f29d60cb8ed5',
    'configuration.py': 'e914aa73614c91703364c77917313da0821ea04a14d73a7836b5cb40abab1671',
    'config.json': 'f7865547ecc1c077c5b1f83913fb9816a6586c676ccf3e0f7f00105a1b0c1c6c',
    'tokenizer.json': 'c6fb5c5bbba5fa5f8332edfb6d8aa67bd7fb3d75365b1765f108201698eaebf5',
    'tokenizer_config.json': '29282daeff3615d49f86c9e6c6fefb3a798a516da39f9297f3fcb2a8b39e0180',
    'model.safetensors': '2c8d2f64f8268ccd5383b7f9bea8e660349aa6a151bd68a5a47f4c129f2a4974'
}
STATE = 'a67bdda4932153e7162c9164f6e6c5e015c83ca31de446de4666a1748bcf6a48'


def original_data(path):
    summary = read(path / 'complete.json')
    require(summary['lexical_parity'], 'missing BM25 parity')
    for filename, sha in summary['files'].items():
        require(digest(path / filename) == sha, filename)
    changes = read(path / 'changed.json')
    return {role: {int(k): v for k, v in items.items()} for role, items in changes.items()}


def restore(original, ids, values):
    require(len(ids) == values.shape[0] == len(set(ids))
            and all(0 <= i < original.shape[0] for i in ids), 'patch row identity')
    if sparse.issparse(original):
        take = np.arange(original.shape[0])
        take[ids] = original.shape[0] + np.arange(len(ids))
        return sparse.vstack((original, values), format='csr')[take]
    out = np.array(original, copy=True)
    out[ids] = values
    return out


def dense_reference(base, role):
    name = DATA + f'/dense/{role}.npy'
    deps = read(base / OLD / 'inputs.json')['dependencies']
    require(digest(base / name) == deps[name], 'PPLX cached rows')
    return np.load(base / name, mmap_mode='r')


def load_dense(base):
    import torch
    from transformers import AutoModel, AutoTokenizer

    folder = (base / 'NG-0014/dense-model').resolve()
    for filename, sha in PPLX.items():
        require(digest(folder / filename) == sha, filename)
    token = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation='sdpa', output_loading_info=True)
    require(not any(info.values()), 'PPLX model load mismatch')
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    require(h.hexdigest() == STATE, 'PPLX parameters changed')
    model.eval().to('cuda')

    @torch.inference_mode()
    def encode(texts):
        batch = token(texts, truncation=False, padding=True, return_tensors='pt').to('cuda')
        hidden = model(**batch, use_cache=False).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        out = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
        require(np.allclose(np.linalg.norm(out, axis=1), 1., atol=1e-5),
                'invalid PPLX vector')
        return out
    return token, encode


def dense_part(folder, role, start, texts, token, encode):
    path = folder / f'{role}-{start:06d}.npy'
    seal = path.with_suffix('.json')
    if seal.exists():
        item = read(seal)
        require(digest(path) == item['sha256'], 'damaged PPLX shard')
        return item
    sizes = np.asarray(token(texts, truncation=False, return_length=True)['length'])
    require(sizes.max() <= 32768, 'PPLX context')
    order = np.argsort(-sizes, kind='stable')
    result = np.empty((len(texts), 1024), dtype=np.float32)
    n = 0
    tick = time.monotonic()
    while n < len(texts):
        b = max(1, min(8, 4096 // int(sizes[order[n]])))
        ids = order[n:n + b]
        result[ids] = encode([texts[i] for i in ids])
        n += len(ids)
        if n % 512 == 0:
            print('PPLX', role, start + n, flush=True)
    np.save(path, result)
    item = dict(file=path.name, rows=len(texts), seconds=time.monotonic() - tick,
                sha256=digest(path), max_tokens=int(sizes.max()))
    write_json(seal, item)
    return item


def patch_encode(args, changes):
    import torch
    from clearml import Task

    require(os.getenv('CUDA_VISIBLE_DEVICES') == '0', 'bind GPU 0')
    mem, busy = map(int, subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True).split(','))
    require(mem < 256 and busy < 6, 'GPU busy, defer')
    torch.cuda.set_per_process_memory_fraction(.75)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.0 original inputs',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    try:
        for name in args.models_to_run:
            reencode(args, changes, name, task.get_logger())
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        task.mark_failed()
        raise
    finally:
        task.close()


def identity(args, name):
    return dict(sha256=digest(args.original / 'changed.json'),
                source=digest(Path(__file__)),
                model=PPLX if name == 'dense' else MODELS[name],
                encoder=digest(Path(__file__).with_name('l1_encode.py')))


def reencode(args, changes, name, logger):
    import torch

    out = args.output / name
    out.mkdir(exist_ok=True, parents=True)
    bind(out / 'identity.json', identity(args, name))
    if (out / 'complete.json').exists():
        return
    torch.cuda.reset_peak_memory_stats()
    report = {}
    if name == 'dense':
        token, encode = load_dense(args.input)
        for role, src, key in [('query', 'queries.jsonl', 'query'),
                               ('document', 'documents.jsonl', 'text')]:
            with (args.input / src).open() as handle:
                panel = [json.loads(next(handle)) for _ in range(32)]
            ids = [i for i, row in enumerate(panel)
                   if role == 'document' or row['split'] == 'fit'][:8]
            require(len(ids) == 8, 'fit probe')
            current = encode([panel[i][key] for i in ids])
            before = dense_reference(args.input, role)[ids]
            error = float(np.max(np.abs(before - current)))
            print('PPLX probe', role, error, flush=True)
            require(error < 1e-4, 'anchor drift')
            report[role + '_probe'] = error
    else:
        encoder = load_encoder(name, args.models)
    for role in ('query', 'document'):
        ids = sorted(changes[role])
        texts = [changes[role][i] for i in ids]
        step = 2048 if name == 'dense' else SHARD
        entries = []
        for start in range(0, len(texts), step):
            batch = texts[start:start + step]
            if name == 'dense':
                item = dense_part(out, role, start, batch, token, encode)
            else:
                item = shard(out, role, start, batch, encoder, 6144)
            entries.append(item)
            rate = sum(i['rows'] for i in entries) / sum(i['seconds'] for i in entries)
            done = start + len(batch)
            print(name, role, done, '/', len(texts), round(rate, 1), 'rows/s', flush=True)
            logger.report_scalar(role, name + ' rows/s', rate, iteration=done)
        report[role] = entries
    report['peak_allocated'] = torch.cuda.max_memory_allocated()
    write_json(out / 'complete.json', report)


def expected_parts(name, role, n, records):
    step, suffix = (2048, 'npy') if name == 'dense' else (SHARD, 'npz')
    expected = [(f'{role}-{start:06d}.{suffix}', min(step, n - start))
                for start in range(0, n, step)]
    require(n > 0 and [(r['file'], r['rows']) for r in records] == expected,
            'replacement order or size')


def restored(args, changes, name, role, count):
    path = args.output / name
    require(read(path / 'identity.json') == identity(args, name), 'delta identity')
    parts = read(path / 'complete.json')[role]
    expected_parts(name, role, len(changes[role]), parts)
    blobs = []
    for item in parts:
        f = path / item['file']
        require(read(f.with_suffix('.json')) == item and digest(f) == item['sha256'],
                'replacement integrity')
        if name == 'dense':
            block = np.load(f, allow_pickle=False)
            require(block.shape == (item['rows'], 1024)
                    and np.allclose(np.linalg.norm(block, axis=1), 1., atol=1e-5),
                    'PPLX rows')
        else:
            block = sparse.load_npz(f)
            require(block.shape == (item['rows'], item['dim'])
                    and block.nnz == item['nnz'] and np.isfinite(block.data).all()
                    and (block.data >= 0).all(), 'sparse rows')
        blobs.append(block)
    if name == 'dense':
        old = dense_reference(args.input, role)
        patch = np.concatenate(blobs)
    else:
        old = encoded(args.prefix / name, role, count, name)
        patch = sparse.vstack(blobs, format='csr')
    require(old.shape[0] == count and old.shape[1] == patch.shape[1], 'reference rows')
    return restore(old, sorted(changes[role]), patch)


def rank_dense(out, queries, fit, val, docs, raw, lexical_pair):
    ld, lq = lexical_pair
    docs = docs.astype(np.float64)
    series = {'dense': [], 'bm25': [], 'dense_mix': []}

    def get_scores(i):
        dense = docs @ raw[i].astype(np.float64)
        lex, lw = score(ld, lq[i])
        return dense, lex, 0, lw

    alpha, grid = calibrate(fit, get_scores, queries)
    write_json(out / 'fit.json', dict(alpha=alpha, grid=grid, ids=fit))
    with (out / 'ranks.jsonl').open('x') as f:
        for n, i in enumerate(val):
            d, l, _, _ = get_scores(i)
            gold = queries[i]['positives']
            items = dict(dense=ranked(d, gold), bm25=ranked(l, gold),
                         dense_mix=ranked((1 - alpha) * normalize(d) + alpha * normalize(l),
                                          gold))
            check = sorted(set(gold + items['dense']['top100']))
            test = np.einsum('ij,j->i', docs[check], raw[i].astype(np.float64), optimize=False)
            np.testing.assert_allclose(d[check], test, rtol=0, atol=1e-12)
            for k, v in items.items():
                check_rank(v, N)
                series[k].append({m: v[m] for m in ('ndcg10', 'recall10', 'recall100')})
            f.write(json.dumps(dict(query_index=i, **items), allow_nan=False) + '\n')
            if n % 256 == 0:
                print('dense full text', n, '/', len(val), flush=True)
    return dict(alpha=alpha, rows=len(val)), series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['encode', 'dense', *MODELS])
    p.add_argument('--models-to-run', nargs='+', choices=['dense', *MODELS],
                   default=['dense', *MODELS])
    for key in ('input', 'models', 'output', 'prefix', 'original'):
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    queries, fit, val = panels(args.input)
    changes = original_data(args.original)
    name = args.action
    if name == 'encode':
        patch_encode(args, changes)
        return
    docs = restored(args, changes, name, 'document', N)
    raw = restored(args, changes, name, 'query', len(queries))
    matrices = (sparse.load_npz(args.original / 'bm25.npz').tocsc(),
                sparse.load_npz(args.original / 'lexical-queries.npz'))
    if name == 'dense':
        out = args.output / 'eval' / name
        out.mkdir(parents=True, exist_ok=False)
        stats, series = rank_dense(out, queries, fit, val, docs, raw, matrices)
        summarize(out, stats, series, queries, val, {})
        return
    refs = read(args.output / 'eval/dense/complete.json')['rows']
    for profile in ('full', 'compact'):
        out = args.output / 'eval' / name / profile
        out.mkdir(parents=True, exist_ok=False)
        stats, series = rank_sparse(out, queries, fit, val, docs, raw,
                                    matrices, profile == 'compact')
        summarize(out, stats, series, queries, val, refs)


if __name__ == '__main__':
    main()
