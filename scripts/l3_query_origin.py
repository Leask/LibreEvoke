"""L3.4s: attribute frozen postings on authored CPU examples, never a corpus."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from l3_supply import require
from l3_train_readout import project


TOL = 1e-8


def trace(scores, indices, values, gate, pooled):
    """Return raw and admitted source positions. Keep native boundary ties."""
    n, width = scores.shape
    k = indices.shape[1]
    require(0 < k <= width and n > 0 and indices.shape == values.shape == (n, k)
            and indices.dtype.kind in 'iu' and np.all((indices >= 0) & (indices < width))
            and gate.shape == pooled.shape == (width,) and np.isfinite(gate).all()
            and np.isfinite(scores).all(), 'Invalid trace')
    allowed = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(allowed, indices, True, axis=1)
    require(np.all(allowed.sum(1) == k)
            and np.array_equal(np.take_along_axis(scores, indices, axis=1), values)
            and (np.where(allowed, -np.inf, scores).max(1) <= values.min(1)).all(),
            'Broken top-k')
    admitted = np.where(allowed, scores, -np.inf)
    peak = admitted.max(0)
    check = (np.maximum(peak, 0) * np.maximum(gate, 0)).astype(np.float16)
    require(np.isfinite(check).all() and np.array_equal(check, pooled), 'Broken pool')
    return scores.argmax(0), admitted.argmax(0)


def pair(keys, w, h, alt, e, d, heads):
    """Test the centered difference on the identical Q64 support and D192 pair."""
    w, h, alt, e, d = [np.asarray(x, dtype=np.float64) for x in (w, h, alt, e, d)]
    require(w.min() > 0 and d.shape == w.shape and np.isfinite(d).all(), 'Pair')
    original, changed = [project(keys, w, states, e, heads).weights @ d
                         for states in (h, alt)]
    coeff = w * (d - (w @ d) / w.sum())
    matrix = (coeff[:, None] * e).T @ (alt - h)
    delta = changed[1:] - original[1:]
    expected = np.einsum('nij,ij->n', heads, matrix)
    error = float(np.max(abs(expected - delta)))
    limit = float(.25 * np.linalg.svd(matrix, compute_uv=False).sum())
    require(original[0] == changed[0] and error <= TOL
            and max(abs(delta)) <= limit + TOL, 'Centered identity')
    return dict(bound=limit, error=error, correction=float(abs(original[1:] - original[0]).sum()),
                effect=float(abs(delta).sum()), changed=int((abs(delta) > TOL).sum()),
                crossings=int(((original[1:] * changed[1:] < 0) & (abs(delta) > TOL)).sum()))


def support(scores, raw, top, pooled, limit=64):
    """Exploratory only: compare the retained prefix with positive omitted keys."""
    order = np.argsort(-pooled, kind='stable')
    live = order[pooled[order] > 0]
    kept, tail = live[:limit], live[limit:]
    missing = raw[tail] != top[tail]
    positions = top[kept]
    require(len(kept) > 0, 'Empty trace')
    rank = (scores[positions] > scores[positions, kept, None]).sum(1) + 1
    markers = np.isin(positions, (0, 1, len(scores) - 1))
    return dict(outside=len(tail), outside_mismatch=int(missing.sum()),
                outside_mass=float(pooled[tail].sum(dtype=np.float64)),
                outside_lost_mass=float(pooled[tail[missing]].sum(dtype=np.float64)),
                first_outside_mismatch=(limit + 1 + int(np.argmax(missing)) if missing.any() else None),
                positions=len(np.unique(positions)), markers=int(markers.sum()),
                source_rank_max=int(rank.max()), source_rank_mean=float(rank.mean()))


def measure(result, arrays, basis, doc, heads):
    """Compare positive keys only; a tied excluded source is not a strict drop."""
    scores, indices, values, gate, pooled, hidden = arrays
    raw, top = trace(scores, indices, values, gate, pooled)
    ids = result['keys']
    require(np.array_equal(ids, np.sort(np.argsort(-pooled, kind='stable')[:64]))
            and np.array_equal(result['weights'], pooled[ids]), 'Support')
    keys = ids[pooled[ids] > 0]
    w = pooled[keys].astype(np.float64)
    a, b = raw[keys], top[keys]
    lost = a != b
    delta = doc[0, keys].astype(np.float64) - doc[1, keys]
    strict = scores[a, keys] > scores[b, keys]
    ties = (scores[:, keys] == scores[a, keys]).sum(0) > 1
    x, e = result['vectors'][:, pooled[ids] > 0, :]
    require(np.array_equal(x, hidden[a]) and np.array_equal(e, basis[keys])
            and int(ties.sum()) == result['ties'], 'Extractor mismatch')
    v = hidden[b]
    distance = np.linalg.norm(x - v, axis=1)
    cutoff = values.min(1)
    boundary = scores[a, keys] == cutoff[a]
    direct = abs(w * delta)
    centered = w * abs(delta - (w @ delta) / w.sum())
    return dict(tokens=len(hidden), live=len(keys), mismatch=int(lost.sum()),
                lower=int(strict.sum()), tied_peak=int(ties.sum()),
                tied_cut=int((lost & boundary).sum()), direct_keys=int((lost & (delta != 0)).sum()),
                mass=float(w.sum()), lost_mass=float(w[lost].sum()),
                distance_sum=float(distance[lost].sum(dtype=np.float64)),
                direct=float(direct.sum()), lost_direct=float(direct[lost].sum()),
                centered=float(centered.sum()), lost_centered=float(centered[lost].sum()),
                support=support(scores, raw, top, pooled),
                **pair(keys, w, x, v, e, delta, heads))


def panel(rows):
    totals = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ('error', 'support')}
    totals['error_max'] = max(row['error'] for row in rows)
    totals['affected'] = sum(r['mismatch'] > 0 for r in rows)
    totals['changed_queries'] = sum(r['changed'] > 0 for r in rows)
    return dict(totals=totals, rows=rows)


def encoded(model, tok, role, texts, basis):
    """Tap aten.topk in the same inference call, without changing the model."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from l3_train_features import batch
    from l3_visibility import CONTENT, payload, raw_inputs, witness

    raw = raw_inputs(tok, texts)
    require(len(raw) == 8 and all(0 < len(x) <= CONTENT for x in raw), 'Lengths')
    witness(tok, texts, role, raw)
    payloads = [payload(x, role) for x in raw]
    sizes = [len(x) + 3 for x in raw]
    require(sum(sizes) <= model.settings['head_chunk_size'], 'One head call')
    taps, picks, outputs = [], [], []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.topk.default and taps and args[0] is taps[0][1]:
                require(args[1] == 32, 'Unexpected top-k')
                picks.append(result)
            return result

    def head_hook(_, args, output):
        taps.append((args[0], output))

    def pool_hook(_, args, output):
        outputs.append(output['sentence_embedding'])

    head = model.head.register_forward_hook(head_hook)
    pool = model.register_forward_hook(pool_hook)
    try:
        with Observe():
            result = batch(model, role, payloads, basis)
    finally:
        head.remove()
        pool.remove()
    require(len(taps) == len(picks) == len(outputs) == 1, 'Missing native witness')
    hidden, scores = taps[0]
    values, indices = picks[0]
    parts = [x.split(sizes) for x in (scores, indices, values)]
    states = torch.nn.functional.normalize(hidden.float(), dim=1).split(sizes)
    gate = model.head.gate_relu_phi.numpy()
    for i, (z, k, v) in enumerate(zip(*parts, strict=True)):
        row = {name: x[i] for name, x in result.items()}
        arrays = z.numpy(), k.numpy(), v.numpy(), gate, outputs[0][i].numpy(), states[i].numpy()
        yield row, arrays


def load(folder, source):
    """Use separately pinned files; never let a model directory supply code."""
    import torch
    import transformers

    from l3_coupled_probe import PINS, SOURCE, digest
    from l3_visibility import ROLES

    require(digest(source) == SOURCE and set(p.name for p in folder.iterdir()) == set(PINS)
            and all(digest(folder / name) == h for name, h in PINS.items()), 'Files')
    spec = importlib.util.spec_from_file_location('modeling_slideon', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model, info = module.SlideOnModel.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True, dtype='auto',
        attn_implementation='sdpa', output_loading_info=True)
    tok = transformers.AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False)
    tok.pad_token_id = tok.mask_token_id
    require(not any(info.values()) and model.settings['token_k'] == 32
            and not model.config.skip_token_ids and model.head.lift.weight.dtype == torch.float32
            and model.device.type == 'cpu' and tok.padding_side == 'right'
            and (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (2, 1, 4), 'Model')
    for role, marker in ROLES.items():
        require(not model.settings['prompts'][role] and model.settings.get(role + '_max_active_dims') is None
                and tok.convert_tokens_to_ids(model.config.tokenizer_settings[role + '_prefix']) == marker, 'Role')
    return model.eval().requires_grad_(False), tok


def observe(model, tok, heads):
    import torch
    from l3_coupled_probe import TRIPLES

    basis = torch.nn.functional.normalize(model.head.W_enc.T @ model.head.lift.weight, dim=1)
    queries = [t[0] for t in TRIPLES]
    texts = [text for t in TRIPLES for text in t[1:]]
    docs = np.zeros((16, 32768), np.float32)
    for start in (0, 8):
        block = encoded(model, tok, 'document', texts[start:start + 8], basis)
        for i, (row, arrays) in enumerate(block, start):
            trace(*arrays[:5])
            pooled = arrays[4]
            keys = np.sort(np.argsort(-pooled, kind='stable')[:192])
            require(np.array_equal(keys, row['keys'])
                    and np.array_equal(pooled[keys], row['weights']), 'Document support')
            docs[i, keys] = pooled[keys]
    extended = [q + ' ' + queries[(i + 2) % 8] for i, q in enumerate(queries)]
    results = {}
    for name, items in [('original', queries), ('stress', extended)]:
        block = encoded(model, tok, 'query', items, basis)
        rows = [measure(row, arrays, basis.numpy(), docs[2 * i:2 * i + 2], heads)
                for i, (row, arrays) in enumerate(block)]
        require(len(rows) == 8, 'Panel size')
        results[name] = panel(rows)
    return results


def main():
    from importlib.metadata import version
    import torch

    from l3_coupled_probe import MULTI, PINS, SOURCE
    from l3_train_spectrum import unpack

    names = ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors', 'scipy')
    versions = {p: version(p) for p in names}
    require(versions['torch'] == '2.9.1' and versions['transformers'] == '5.11.0'
            and versions['tokenizers'] == '0.22.2' and torch.get_num_threads() == 1, 'Runtime')
    packet = json.load(sys.stdin)
    heads = unpack(packet)
    model, tok = load(*map(Path, sys.argv[1:]))
    with torch.inference_mode():
        result = observe(model, tok, heads)
    print(json.dumps(dict(result=result, source=SOURCE, weights=PINS, revision=MULTI,
                          tc3101=packet['done'], versions=versions), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
