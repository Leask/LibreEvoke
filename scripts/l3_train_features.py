"""Frozen mSlideOn features from a redacted TRAIN slate. No held labels."""

import json
import os

import numpy as np
import torch
from torch.nn.functional import normalize

from l3_coupled_probe import MULTI, PINS, SOURCE, digest, load_model
from l3_supply import require
from l3_supply_run import ROOT, encode, sha
from l3_train_reader import pinned, read
from l3_visibility import ROLES


SOURCE_RUN = 'ta3103'
SOURCE_PIN = 'f0f506bb03166623ff9e13d65adb2c484f4f142367b24cf4cdd8a234f08ec125'
STAGES = (32, 256)


def source():
    folder = ROOT / 'results' / SOURCE_RUN
    doc = json.loads(pinned(folder / 'receipt.json', SOURCE_PIN))
    require(json.loads((folder / 'done.json').read_bytes()) == {'sha256': SOURCE_PIN}
            and not os.path.lexists(folder / 'failure.json'), 'Draw terminal')
    return folder, doc['result']


def prefix(name, n):
    folder, summary = source()
    path = name + '.json'
    raw = pinned(folder / path, summary['files'][path])
    items = json.loads(raw)
    require(len(items) == summary['fit'] == 2048, 'Panel size')
    for count in STAGES:
        expected = summary['prefixes'][str(count)]
        pin = expected['inputs'] if name == 'inputs' else expected['labels'][name]
        require(sha(encode(items[:count])) == pin, 'Prefix')
    require(n in STAGES, 'Unscheduled prefix')
    return encode(items[:n])


def features(keys, weights, hidden, logits, basis):
    """Represent a short query by inactive rows with weight zero."""
    live = weights > 0
    chosen = keys[live]
    scores = logits.index_select(1, chosen)
    values, pos = scores.max(dim=0)
    h = normalize(hidden.float(), dim=1)[pos]
    require(len(pos) and torch.isfinite(scores).all()
            and (h.norm(dim=1) - 1).abs().max() < 1e-5, 'Query states')
    blocks = torch.zeros((2, len(keys), h.shape[1]), dtype=h.dtype, device=h.device)
    blocks[0, live] = h
    blocks[1, live] = basis[chosen]
    return blocks, int(((scores == values).sum(dim=0) > 1).sum())


def batch(model, role, rows, basis):
    device = basis.device
    seq = [torch.from_numpy(np.frombuffer(x, dtype='<u4').astype(np.int64)) for x in rows]
    ids = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True, padding_value=4).to(device)
    sizes = list(map(len, seq))
    mask = torch.arange(ids.shape[1], device=device)[None] < torch.tensor(sizes, device=device)[:, None]
    require(0 < len(rows) <= 8 and ids.numel() <= 4096, 'Encoder budget')
    taps = []
    query = role == 'query'
    if query:
        def capture(_, inputs, output):
            taps.append((inputs[0], output))

        handle = model.head.register_forward_hook(capture)
    try:
        pooled = model(input_ids=ids, attention_mask=mask.long(), task=role)['sentence_embedding']
    finally:
        if query:
            handle.remove()
    require(pooled.shape == (len(rows), 32768) and torch.isfinite(pooled).all()
            and pooled.min() >= 0 and torch.equal(pooled.float(), pooled.half().float()),
            'Pooled precision')
    limit = 64 if query else 192
    keys = pooled.argsort(dim=1, descending=True, stable=True)[:, :limit].sort(dim=1).values
    weights = pooled.gather(1, keys)
    require((weights.max(dim=1).values > 0).all(), 'Empty student support')
    out = dict(keys=keys.int().cpu().numpy(), weights=weights.float().cpu().numpy())
    if query:
        states, logits = [torch.cat(parts) for parts in zip(*taps, strict=True)]
        require(states.shape == (sum(sizes), 128) and logits.shape == (sum(sizes), 32768),
                'Unexpected tap geometry')
        traces = [features(k, w, h, z, basis) for k, w, h, z in zip(
            keys, weights, states.split(sizes), logits.split(sizes), strict=True)]
        out['vectors'] = torch.stack([x[0] for x in traces]).cpu().numpy()
        out['ties'] = np.asarray([x[1] for x in traces], dtype=np.int32)
    return out


def join(qk, qw, dk, dw):
    """Compare every compact product with independent scatter-and-dot."""
    n, size = qk.shape
    require(n and qw.shape == qk.shape and dk.shape == dw.shape
            and dk.shape[:2] == (n, 5), 'Join dimensions')
    for k, w in ((qk, qw), (dk, dw)):
        require(k.dtype == np.int32 and 0 <= k.min() and k.max() < 32768
                and np.all(np.diff(k, axis=-1) > 0)
                and np.isfinite(w).all() and w.min() >= 0 and w.max(axis=-1).min() > 0
                and np.array_equal(w, w.astype('f2')), 'Posting format')
    hits = np.zeros((n, 5, size), dtype=np.float64)
    q = np.zeros(32768)
    doc = np.zeros_like(q)
    for i in range(n):
        q[qk[i]] = qw[i]
        for j in range(5):
            ids = dk[i, j]
            doc[ids] = dw[i, j]
            where = ids.searchsorted(qk[i]).clip(max=len(ids) - 1)
            matches = qk[i] == ids[where]
            hits[i, j, matches] = dw[i, j, where[matches]]
            require(float(q @ doc) == float(qw[i] @ hits[i, j]), 'Score replay')
            doc[ids] = 0.
        q[qk[i]] = 0.
    return hits


def validate(x):
    n = len(x['qk'])
    require(x['qk'].shape == (n, 64) and x['dk'].shape == (n, 5, 192)
            and x['lex'].shape == (n, 5) and np.isfinite(x['lex']).all()
            and x['lex'].min() >= 0 and x['vectors'].shape == (n, 2, 64, 128),
            'Slate layout')
    norm = np.linalg.norm(x['vectors'], axis=-1)
    require(np.allclose(norm, (x['qw'] > 0)[:, None, :], atol=1e-5, rtol=0),
            'Active basis')
    return join(x['qk'], x['qw'], x['dk'], x['dw'])


def block(model, examples, basis):
    out = {}
    for role, rows in (('query', [v.query for v, _ in examples]),
                       ('document', [d for v, _ in examples for d in v.documents])):
        batches = [batch(model, role, rows[j:j + 8], basis) for j in range(0, len(rows), 8)]
        result = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        for name in ('keys', 'weights'):
            values = result[name]
            if role == 'document':
                values = values.reshape(len(examples), 5, 192)
            out[role[0] + name[0]] = values
        if role == 'query':
            out.update(vectors=result['vectors'], ties=result['ties'])
    out['lex'] = np.asarray([values for _, values in examples], dtype=np.float64)
    validate(out)
    return out


@torch.no_grad()
def extract(out):
    data = read(prefix('inputs', 256), prefix('blind', 256), (0, 0), 256)
    require(torch.cuda.mem_get_info()[0] > 21 * 2 ** 30, 'GPU availability')
    torch.manual_seed(31011)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load_model(ROOT.parent)
    model = model.cuda()
    for role in ROLES:
        tag = model.config.tokenizer_settings[role + '_prefix']
        require(tok.convert_tokens_to_ids(tag) == ROLES[role] and not model.settings['prompts'][role]
                and model.settings.get(role + '_max_active_dims') is None, 'Role')
    basis = normalize(model.head.W_enc.T.float() @ model.head.lift.weight.float(), dim=1)
    require(basis.shape == (32768, 128) and (basis.norm(dim=1) - 1).abs().max() < 1e-5,
            'Atom dictionary')
    files, start, stats = {}, 0, []
    for end in STAGES:
        x = block(model, data[start:end], basis)
        name = f'block-{start}-{end}.npz'
        path = out / name
        with path.open('xb') as fd:
            np.savez(fd, **x)
            fd.flush()
            os.fsync(fd.fileno())
        files[name] = digest(path)
        with np.load(path, allow_pickle=False) as saved:
            require(set(saved.files) == set(x)
                    and all(np.array_equal(saved[k], v) for k, v in x.items()), 'Feature readback')
        stats.append(dict(start=start, end=end, ties=int(x['ties'].sum()),
                          qnz=int((x['qw'] > 0).sum()), dnz=int((x['dw'] > 0).sum()),
                          comparisons=5 * (end - start)))
        print('Verified', end, files[name], flush=True)
        start = end
    torch.cuda.synchronize()
    require(torch.cuda.max_memory_allocated() < 20 * 2 ** 30, 'GPU budget')
    return dict(draw=SOURCE_PIN, model=MULTI, source=SOURCE, pins=PINS, blocks=stats,
                files=files, peak_cuda=torch.cuda.max_memory_allocated())
