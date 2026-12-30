"""Offline L3.20 driver; accepts no texts, corpora or evaluation paths."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from l3_binding import (
    ALPHA, CATALOGS, Code, SEED, confusion, fit, gate, labels, samples, score,
)
from l3_coupled_probe import MULTI, SOURCE
from l3_query_origin import encoded, load, trace
from l3_supply import require
from l3_visibility import raw_inputs


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def extract(model, tok, basis, role, size):
    src = samples(role, size)
    rows = []
    prefix = sha256()
    whole = sha256()
    for start in range(0, len(src), 8):
        pack = src[start:start + 8]
        texts = [r.text for r in pack]
        # The high-level witness leaves padding on the shared Rust tokenizer.
        raw = raw_inputs(tok, texts)
        tagged = tok.backend_tokenizer.encode_batch(texts, add_special_tokens=False)
        require([record.ids for record in tagged] == raw, 'Offset binding')
        outputs = encoded(model, tok, role, texts, basis)
        for example, record, output in zip(pack, tagged, outputs, strict=True):
            result, arrays = output
            z, k, values, phi, pooled, h = arrays
            _, admitted = trace(z, k, values, phi, pooled)
            require(len(h) == len(record.ids) + 3 and h.shape[1] == 128, 'Token count')
            tags = labels(example, record.offsets)
            active = result['weights'] > 0
            ids = result['keys'][active]
            weights = result['weights'][active]
            winners = admitted[ids]
            require(len(ids) and np.array_equal(weights, pooled[ids])
                    and np.array_equal(h.shape[:1], tags.shape)
                    and np.all(np.isfinite(h)), 'Trace consistency')
            if role == 'query':
                require(np.array_equal(result['vectors'][0, active], h[winners]), 'State')
            row = Code(example, h.copy(), tags, winners, ids, weights)
            rows.append(row)
            for a in (row.keys, row.weights, row.tags, row.winners, row.hidden):
                for dst in ([whole, prefix] if len(rows) <= 72 else [whole]):
                    dst.update(str((a.dtype.str, a.shape)).encode() + b'\0')
                    dst.update(a.tobytes())
    return rows, dict(pilot=prefix.hexdigest(), complete=whole.hexdigest(),
                      inputs=digest([x.text for x in src]))


def evaluate(data, size):
    out = {}
    for domain in CATALOGS:
        combined = data['query'] + data['document']
        heads = [fit(combined, domain, corrupt) for corrupt in (False, True)]
        matrices = {}
        held = {}
        for role, rows in data.items():
            use = [r for r in rows if r.example.domain == domain]
            held[role] = [[r for r in use if r.example.layout == i] for i in range(2)]
            require(all(len(v) == size * (size - 1) for v in held[role]), 'Fold')
            matrices[role] = [confusion(use, h) for h in heads]
        scores = {str(i) + str(j): score(q, d, heads)
                  for i, q in enumerate(held['query'])
                  for j, d in enumerate(held['document'])}
        out[domain] = dict(scores=scores, confusion=matrices,
                           heads=[sha256(h.tobytes()).hexdigest() for h in heads])
    return dict(results=out, gate=gate(out, size))


def main(folder, source, size):
    import torch

    start = time.monotonic()
    require(size in (4, 12), 'Size')
    versions = {k: version(k) for k in
                ('torch', 'transformers', 'tokenizers', 'numpy', 'scipy')}
    require(versions['torch'] == '2.9.1' and versions['transformers'] == '5.11.0'
            and versions['tokenizers'] == '0.22.2', 'Runtime')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    model, tok = load(folder, source)
    data, hashes = {}, {}
    with torch.inference_mode():
        basis = torch.nn.functional.normalize(model.head.W_enc.T @ model.head.lift.weight, dim=1)
        for role in ('query', 'document'):
            data[role], hashes[role] = extract(model, tok, basis, role, size)
    result = evaluate(data, size)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        rss *= 1024
    elapsed = time.monotonic() - start
    require(elapsed < 300 and rss < 4 * 2 ** 30, 'Resource envelope')
    return dict(revision=MULTI, source=SOURCE, size=size, alpha=ALPHA, seed=SEED,
                versions=versions, trace=hashes, **result, elapsed_s=elapsed, peak_bytes=rss)


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])),
                     sort_keys=True, allow_nan=False))
