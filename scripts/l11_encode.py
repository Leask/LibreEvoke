"""L1.1a-c: offline text-only embedding with pinned models and batch checks."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import bind, check, digest, load_encoder, write_json

PINS = Path(__file__).with_name('l11_pins.json')
PROBE = [
    'Where is the moon?',
    'The Moon is a natural satellite of the Earth.',
    'The cost of a loan depends on the interest rate and time to maturity.',
]


def verify(folder, spec):
    expected = spec['files']
    actual = {p.name for p in folder.iterdir()
              if p.suffix in ('.py', '.safetensors', '.json', '.jinja')}
    check(actual == set(expected), f'Unexpected checkpoint files: {actual ^ set(expected)}')
    for name, oid in expected.items():
        path = folder / name
        check(not path.is_symlink(), name)
        if len(oid) == 64:
            value = digest(path)
        else:
            raw = path.read_bytes()
            value = hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()
        check(value == oid, name)


def wem(folder, tag):
    import torch
    import transformers as hf

    spec = json.loads(PINS.read_text())[tag]
    verify(folder, spec)
    check(hf.__version__ == '5.11.0', 'WeMM Transformers version')
    opts = dict(local_files_only=True, trust_remote_code=True)
    processor = hf.AutoProcessor.from_pretrained(str(folder.resolve()), **opts)
    model, info = hf.AutoModel.from_pretrained(
        str(folder.resolve()), **opts, dtype=torch.bfloat16,
        attn_implementation='sdpa', use_safetensors=True, output_loading_info=True,
    )
    check(not any(info.get(k) for k in ('missing_keys', 'unexpected_keys',
                                        'mismatched_keys', 'error_msgs')), str(info))
    model.eval().to('cuda')

    @torch.inference_mode()
    def encode(rows, role):
        batch = [processor(text=text) for text in rows]
        length = max(x['input_ids'].size(-1) for x in batch)
        inputs = {}
        for key in ('input_ids', 'attention_mask', 'position_ids'):
            if key in batch[0]:
                values = [torch.nn.functional.pad(
                    x[key], (0, length - x[key].size(-1))) for x in batch]
                inputs[key] = torch.cat(values, dim=-2).to('cuda')
        return model(**inputs).embeddings.float().cpu().numpy()

    return encode


def baseline(base, tag):
    if tag == 'pplx':
        from l1_delta import load_dense
        _, encode = load_dense(base / 'input')
        return lambda rows, role: encode(rows)
    encode, _, _ = load_encoder(tag, base / 'models')
    return encode


def probe(encode, batch):
    import torch

    ref = np.concatenate([encode([t], 'query') for t in PROBE])
    start = time.perf_counter()
    rows = (PROBE * batch)[:batch]
    result = encode(rows, 'query')
    elapsed = time.perf_counter() - start
    matrix = result @ ref.T
    norm = np.linalg.norm(result, axis=1)
    similarity = matrix / norm[:, None] / np.linalg.norm(ref, axis=1)
    agreement = float(similarity[np.arange(batch), np.arange(batch) % 3].min())
    check(agreement > .998, f'Batch drift: {agreement}')
    return dict(cos_min=agreement, dim=int(ref.shape[1]), examples=batch,
                seconds=elapsed, peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def run(args):
    import torch

    check(torch.cuda.mem_get_info()[0] > 21 * 2**30, 'GPU busy')
    root, tag = Path.cwd(), args.model
    out = root / 'out' / tag
    out.mkdir(parents=True, exist_ok=True)
    dense = tag in ('9B', '5B', 'pplx')
    encode = (wem(root / 'models' / tag, tag) if tag in ('9B', '5B')
              else baseline(root.parent, tag))
    stats = probe(encode, args.batch)
    print(tag, stats, flush=True)
    write_json(out / 'probe.json', stats)
    if not args.panel:
        return
    panel = json.loads(args.panel.read_text())
    out = out / args.panel.stem
    out.mkdir(exist_ok=True)
    bind(out / 'binding.json', dict(panel=digest(args.panel), model=tag,
                                    pins=digest(PINS), source=digest(Path(__file__)),
                                    batch=args.batch))
    for role in ('query', 'document'):
        rows = [r['text'] for r in panel[role]]
        for start in range(0, len(rows), 512):
            path = out / f'{role}-{start:06}.npz'
            if path.exists():
                continue
            then = time.perf_counter()
            part = rows[start:start + 512]
            order = np.argsort(list(map(len, part)), kind='stable')
            pieces = []
            for offset in range(0, len(order), args.batch):
                group = [part[i] for i in order[offset:offset + args.batch]]
                x = encode(group, role)
                check(np.isfinite(x).all() and (np.linalg.norm(x, axis=1) > 0).all(),
                      'Non-finite or empty embedding')
                pieces.append(x if dense else sparse.csr_matrix(x))
            stack = np.vstack if dense else sparse.vstack
            values = stack(pieces)[np.argsort(order)]
            tmp = path.with_suffix('.tmp.npz')
            if dense:
                np.savez(tmp, x=values)
            else:
                sparse.save_npz(tmp, values)
            tmp.replace(path)
            print(tag, role, start, values.shape, round(time.perf_counter() - then, 2),
                  flush=True)
    stats['peak_mib'] = torch.cuda.max_memory_allocated() / 2**20
    write_json(out / 'done.json', stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=['9B', '5B', 'pplx', 'slideon', 'sparseup'])
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--panel', type=Path)
    run(p.parse_args())
