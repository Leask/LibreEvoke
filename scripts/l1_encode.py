"""L1.0 frozen encoding: immutable NG85 row order and model-native weights."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import sparse


INPUTS = {
    'documents.jsonl': 'f2bd62b94760117b0b55b39d5210dfd71bb10a09c670a83982ca0aaa841e98bc',
    'queries.jsonl': '388bbc655706ea644f53ea502c5153b52f06a22aa14ae79dd3b72f675837d009',
}
MODELS = {
    'sparseup': {
        'name': 'Linkup-Platform/linkup-sparseup-embed-v2',
        'revision': '7165075edb8c7e5e6d1125aa8a6a753d3c50c5d8',
        'sha256': '066ff8a8ddd66bc40acbc9361888c88d5ac8cab0dabb5369e9f2674ccb24a206',
        'blobs': {
            'config.json': 'eec2575a81ece58bd972ee1d8826419f4f1d6277',
            'modeling_splade.py': '27a28029c6871e1f98d6e6e4e4afdc7bba916733',
            'tokenizer.json': '024d80177b1c6b31e51e515a0c748a58f189fccd',
            'tokenizer_config.json': 'ac930c64df6d755d675016b737a81f0c0c3992c9'
        }
    },
    'slideon': {
        'name': 'lightonai/SlideOn',
        'revision': '370c600e9886afc43ff8026695261e56ecfaa011',
        'sha256': 'a06ae32e0a4736077f1997f02eb80b4460626e4ea665d60f1e5335dbb1165f6e',
        'blobs': {
            'config.json': 'a82bc9cb808d6493680bf4abbacb01bcf212a298',
            'modeling_slideon.py': '14ceea5c2fa169c4079f09a12203ea26f28e6311',
            'tokenizer.json': 'ed5fc997a0a16575fa413aecbba1a785afd368cd',
            'tokenizer_config.json': '70b54b8ee5a88c7edc0537b11e4a9bd4032d262a'
        }
    }
}
SHARD = 8192


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, obj):
    payload = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)
    tmp = path.with_suffix('.partial')
    tmp.write_text(payload + '\n', encoding='utf-8')
    tmp.replace(path)


def bind(path, identity):
    if path.exists():
        check(json.loads(path.read_text()) == identity, f'Changed inputs: {path}')
    else:
        write_json(path, identity)


def load_rows(root):
    for name, expected in INPUTS.items():
        check(digest(root / name) == expected, name)
    with (root / 'queries.jsonl').open() as f:
        queries = [json.loads(line) for line in f]
    check(len(queries) == 18432, 'query count')
    check(sum(r['split'] == 'fit' for r in queries) == 16384, 'fit')
    check(sum(r['split'] == 'validation' for r in queries) == 2048, 'val')
    with (root / 'documents.jsonl').open() as f:
        docs = [json.loads(line)['text'] for line in f]
    check(len(docs) == 290609, 'document count')
    fit = [r['query'] for r in queries if r['split'] == 'fit']
    return [r['query'] for r in queries], docs, fit


def load_encoder(name, models):
    import torch
    from transformers import AutoTokenizer

    spec = MODELS[name]
    folder = (models / spec['name'] / spec['revision']).resolve()
    check(digest(folder / 'model.safetensors') == spec['sha256'], 'weights')
    for file, expected in spec['blobs'].items():
        raw = (folder / file).read_bytes()
        blob = b'blob %d\0' % len(raw) + raw
        check(hashlib.sha1(blob).hexdigest() == expected, file)

    module, cls = ('modeling_splade', 'SpladeModel') if name == 'sparseup' else (
        'modeling_slideon', 'SlideOnModel'
    )
    loader = importlib.util.spec_from_file_location(module, folder / (module + '.py'))
    lib = importlib.util.module_from_spec(loader)
    sys.modules[module] = lib
    loader.loader.exec_module(lib)
    model, info = getattr(lib, cls).from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True,
        attn_implementation='sdpa', dtype='auto', output_loading_info=True,
    )
    check(not any(info.values()), repr(info))
    model.eval().to('cuda')
    token = AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False,
    )
    if name == 'sparseup':
        model._tokenizer = token

    def prefixed(rows, role):
        if name == 'sparseup':
            prefix, _ = model._encode_args(role, None)
            if model.config.add_prefix_space:
                rows = [s if s.startswith(' ') else ' ' + s for s in rows]
        else:
            prefix = model.settings['prompts'][role]
        return [prefix + s for s in rows]

    def lengths(rows, role):
        enc = token(prefixed(rows, role), truncation=False, padding=False,
                    return_length=True)
        return np.asarray(enc['length'])

    @torch.inference_mode()
    def encode(rows, role):
        if name == 'sparseup':
            result = model.encode(rows, kind=role, batch_size=len(rows))
        else:
            batch = token(prefixed(rows, role), padding=True, truncation=False,
                          return_tensors='pt').to('cuda')
            result = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                           task=role)['sentence_embedding'].cpu()
        return result.float().numpy()

    return encode, lengths, str(model.dtype)


def batches(lengths, budget):
    check(0 < lengths.min() and lengths.max() <= 8192, 'input truncation')
    order = np.argsort(-lengths, kind='stable')
    start = 0
    while start < len(order):
        width = int(lengths[order[start]])
        size = min(96, max(1, budget // width))
        yield order[start:start + size]
        start += size


def probe(encode, lengths, q, d):
    checks = []
    for rows, role in ((q[:16], 'query'), (d[:16], 'document')):
        sizes = lengths(rows, role)
        check(sizes.max() <= 8192, 'probe length')
        x = encode(rows, role)
        check(np.isfinite(x).all() and x.min() >= 0, 'invalid activations')
        check(np.all(x.sum(axis=1) > 0), 'probe blank')
        checks.append(x)
    query, doc = checks
    full = query @ doc.T
    csr = (sparse.csr_matrix(query) @ sparse.csr_matrix(doc).T).toarray()
    np.testing.assert_allclose(csr, full, rtol=1e-5, atol=1e-6)
    return float(np.max(np.abs(csr - full)))


def shard(folder, role, offset, texts, encoder, budget):
    path = folder / f'{role}-{offset:06d}.npz'
    receipt = path.with_suffix('.json')
    if receipt.exists():
        stats = json.loads(receipt.read_text())
        check(digest(path) == stats['sha256'], 'damaged completed shard')
        check(len(texts) == stats['rows'], 'shard length')
        return stats

    encode, lengths, _ = encoder
    start = time.monotonic()
    sizes = lengths(texts, role)
    groups = list(batches(sizes, budget))
    blocks = []
    for idx in groups:
        values = encode([texts[i] for i in idx], role)
        block = sparse.csr_matrix(values)
        check(np.isfinite(block.data).all() and (block.data >= 0).all(),
              'invalid activations')
        blocks.append(block)
    restored = np.argsort(np.concatenate(groups))
    matrix = sparse.vstack(blocks, format='csr')[restored]
    tmp = path.with_suffix('.partial.npz')
    sparse.save_npz(tmp, matrix, compressed=False)
    tmp.replace(path)
    stats = dict(
        file=path.name, rows=len(texts), nnz=int(matrix.nnz), dim=matrix.shape[1],
        empty=int(np.sum(np.diff(matrix.indptr) == 0)), sha256=digest(path),
        seconds=time.monotonic() - start, max_tokens=int(sizes.max()),
        sum_tokens=int(sizes.sum()), batches=len(groups),
    )
    write_json(receipt, stats)
    return stats


def run(name, args, inputs, logger):
    import torch
    import transformers

    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=True)
    bind(folder / 'identity.json', {
        'inputs': INPUTS, 'model': MODELS[name], 'budget': args.tokens,
        'torch': str(torch.__version__), 'transformers': transformers.__version__,
        'source': digest(Path(__file__)), 'gpu': torch.cuda.get_device_name(),
        'shard_size': SHARD, 'locked_test': False,
    })
    torch.cuda.reset_peak_memory_stats()
    encoder = load_encoder(name, args.models)
    delta = probe(*encoder[:2], inputs[2], inputs[1])
    print(name, 'fit probe max error', delta, 'dtype', encoder[2], flush=True)
    report = {'probe_error': delta, 'dtype': encoder[2]}
    for role, rows in zip(('query', 'document'), inputs[:2], strict=True):
        stats = []
        for start in range(0, len(rows), SHARD):
            info = shard(folder, role, start, rows[start:start + SHARD],
                         encoder, args.tokens)
            stats.append(info)
            done = start + info['rows']
            rate = done / sum(s['seconds'] for s in stats)
            print(name, role, done, '/', len(rows), round(rate, 1), 'rows/s',
                  'eta', int((len(rows) - done) / rate), 's', flush=True)
            if logger:
                logger.report_scalar(role, name + ' rows/s', rate, iteration=done)
        report[role] = stats
    report['peak_allocated'] = torch.cuda.max_memory_allocated()
    write_json(folder / 'complete.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('input', 'models', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=6144)
    parser.add_argument('--offline-clearml', action='store_true')
    parser.add_argument('--model', choices=MODELS, action='append')
    args = parser.parse_args()
    check(args.tokens > 0, 'token budget')
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '0', 'bind GPU 0 explicitly')
    usage = subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True)
    used, util = map(int, usage.strip().split(','))
    check(used < 256 and util < 6, 'GPU busy, deferred')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import torch

    torch.cuda.set_per_process_memory_fraction(0.75)
    task = None
    if args.offline_clearml:
        from clearml import Task

        Task.set_offline(True)
        task = Task.init(
            project_name='LibEvoke/L1', task_name='L1.0 frozen encoding',
            auto_connect_frameworks=False, auto_connect_arg_parser=False,
            auto_resource_monitoring=False, reuse_last_task_id=False,
        )
        task.connect(dict(inputs=INPUTS, token_budget=args.tokens,
                          models=args.model or list(MODELS)))
    try:
        inputs = load_rows(args.input)
        for name in args.model or MODELS:
            run(name, args, inputs, task.get_logger() if task else None)
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        if task:
            task.mark_failed()
        raise
    finally:
        if task:
            task.close()


if __name__ == '__main__':
    main()
