"""L4 singleton encoder with exact, same-forward posting provenance."""

from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

from l4_run import BASE, ROOT, check, manifest, save, sha, verify
from l4_wikiqa import stable


SUPPLY = '4e0e21f18bafdc09ee4da1ebbb92a120469e36064e5aff33d774202430496da0'
MODEL = 'ef8016025bfd0ea10e44ee27c4038a5852b1018a'
SOURCE = '370c600e9886afc43ff8026695261e56ecfaa011'
CODE = '0714f95b146a0f68405311281399674397c1801fd26d639c5d807a90105ac1f3'
PINS = {
    'model.safetensors': '211a4752e2cf8aaed832ccd52f972f7718377b39730eedaa697bd32184332707',
    'config.json': '14fd2098b9adf0b6f0defc28d0d8042f34b84a3e5232ca1cd2ac698a3bd7c07d',
    'tokenizer_config.json': '5f2ee69f7e50922412aa35ea6137566f3483c869b5fb16e4e8dbb542f98932f5',
    'tokenizer.json': '33b6ce1724e107a3298219a322b4c963fcfcb9c8661bd1f30189bdd0d36c4669',
}
MARKERS = {'query': 256000, 'document': 256001}


def supply():
    return verify(ROOT / 'runs/a01', SUPPLY)


def load():
    import torch
    import transformers

    folder = BASE / 'L2/models/mSlideOn' / MODEL
    path = BASE / 'L1/models/lightonai/SlideOn' / SOURCE / 'modeling_slideon.py'
    check(manifest(folder) == PINS and sha(path) == CODE, 'Model pins')
    check(torch.cuda.device_count() == 1 and torch.get_num_threads() == 1, 'Device')
    torch.manual_seed(41001)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    spec = importlib.util.spec_from_file_location('modeling_slideon', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model, info = module.SlideOnModel.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True, dtype='auto',
        attn_implementation='sdpa', output_loading_info=True)
    tok = transformers.AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False)
    tok.pad_token_id = tok.mask_token_id
    check(not any(info.values()) and model.settings['token_k'] == 32
          and not model.config.skip_token_ids and model.head.lift.weight.dtype == torch.float32
          and tok.is_fast and tok.padding_side == 'right'
          and (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (2, 1, 4), 'Model')
    for role, marker in MARKERS.items():
        tag = model.config.tokenizer_settings[role + '_prefix']
        check(not model.settings['prompts'][role] and tok.convert_tokens_to_ids(tag) == marker
              and model.settings.get(role + '_max_active_dims') is None, 'Role')
    return model.eval().requires_grad_(False).cuda(), tok


def winners(ids, vals, gate, pooled, limit):
    """Reconstruct the *admitted* maxima, not the unmasked head argmax."""
    n, k = ids.shape
    width = len(gate)
    check(n > 0 and 0 < k <= width and ids.min() >= 0 and ids.max() < width
          and vals.shape == ids.shape and pooled.shape == (width,)
          and np.isfinite(vals).all() and np.isfinite(gate).all()
          and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), 'Native topk')
    peak = np.zeros(width, np.float32)
    np.maximum.at(peak, ids, vals)
    predicted = (peak * np.maximum(gate, 0)).astype(np.float16)
    check(np.isfinite(predicted).all() and np.array_equal(predicted, pooled)
          and np.any(pooled > 0), 'Pool mismatch')
    rr, cc = np.nonzero((vals > 0) & (peak[ids] == vals))
    hits = ids[rr, cc]
    freq = np.bincount(hits, minlength=width)
    pos = np.full(width, -1, np.int16)
    pos[hits] = rr
    pos[freq > 1] = -2
    keys = np.sort(np.argsort(-pooled, kind='stable')[:limit])
    pos[pooled == 0] = -1
    return keys.astype(np.int32), predicted[keys], pos[keys]


def locate(pos, offsets, truncated):
    spans = np.full((len(pos), 2), -1, np.int32)
    if not truncated:
        live = (pos >= 2) & (pos < len(offsets) + 2)
        spans[live] = np.asarray(offsets, dtype=np.int32)[pos[live] - 2]
        spans[spans[:, 0] >= spans[:, 1]] = -1
    return spans


def array_digest(*arrays):
    h = sha256()
    for x in arrays:
        h.update(stable([str(x.dtype), list(x.shape)]).encode())
        h.update(x.tobytes())
    return h.hexdigest()


class Encoder:
    def __init__(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        self.model, self.tok = load()
        self.gate = self.model.head.gate_relu_phi.float().cpu().numpy()
        self.seen = {}
        self.counts = Counter()
        self.tap = []
        self.picks = []

        def capture(_, args, output):
            self.tap.append((args[0], output))

        self.model.head.register_forward_hook(capture)

        class Observe(TorchDispatchMode):
            def __torch_dispatch__(observer, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if (func is torch.ops.aten.topk.default and self.tap
                        and args[0] is self.tap[-1][1]):
                    check(args[1] == 32, 'Token budget')
                    self.picks.append(result)
                return result

        self.observe = Observe

    def row(self, role, text, *, reserves=False):
        import torch

        tokens = self.tok(text, add_special_tokens=False, return_offsets_mapping=True,
                          truncation=False, verbose=False)
        raw = tokens['input_ids']
        clipped = len(raw) > 509
        seq = [2, MARKERS[role], *raw[:509], 1]
        n = len(seq)
        check(n > 3 and len(tokens['offset_mapping']) == len(raw), 'Empty encoding')
        ids = torch.tensor([seq + [4] * (512 - n)], device='cuda')
        mask = torch.arange(512, device='cuda').view(1, -1) < n
        self.tap.clear()
        self.picks.clear()
        with self.observe():
            pooled = self.model(input_ids=ids, attention_mask=mask.long(),
                                task=role)['sentence_embedding'][0].float().cpu().numpy()
        check(len(self.tap) == len(self.picks) == 1, 'Missing witness')
        h, scores = self.tap[0]
        v, k = self.picks[0]
        check(h.shape == (n, 128) and scores.shape == (n, 32768) and k.shape == (n, 32)
              and torch.equal(scores.gather(1, k), v), 'Native witness')
        keys, weights, pos = winners(k.cpu().numpy(), v.float().cpu().numpy(),
                                     self.gate, pooled, 64 if role == 'query' else 192)
        states = torch.nn.functional.normalize(h.float(), dim=1).cpu().numpy()
        check(np.isfinite(states).all(), 'Nonfinite context')
        identity = array_digest(np.asarray(seq, '<i4'))
        witness = array_digest(pooled, keys, weights, pos, states)
        self.counts['duplicate'] += int(identity in self.seen)
        check(self.seen.setdefault(identity, witness) == witness, 'Repeated input drift')
        self.counts['clipped'] += int(clipped)
        self.counts['rows'] += 1
        row = dict(keys=keys, weights=weights, pos=pos,
                   spans=locate(pos, tokens['offset_mapping'], clipped),
                   clipped=np.asarray(clipped), tokens=np.asarray(n, np.int32))
        if reserves:
            wide = winners(k.cpu().numpy(), v.float().cpu().numpy(),
                           self.gate, pooled, 2 * len(keys))
            top = np.sort(np.argsort(-wide[1], kind='stable')[:len(keys)])
            check(all(np.array_equal(a[top], b)
                      for a, b in zip(wide, (keys, weights, pos), strict=True)), 'Prefix')
            row.update(wide=wide[0], impact=wide[1], origin=wide[2],
                       active=np.asarray(np.count_nonzero(pooled), np.int32))
        if role == 'query' or reserves:
            row['context'] = np.where((pos >= 0)[:, None], states[pos.clip(min=0)], 0)
        return row, identity, witness


def smoke(docs, train):
    idx = sorted({int(i) for q in train for i in q['marks']})
    texts = [docs[i] for i in idx]
    short, long = min(docs, key=len), max(docs, key=len)
    stress = (long + ' ') * 16
    return {'query': [q['query'] for q in train] + [short, stress, short],
            'document': texts + [short, long, stress, short, stress + short]}


def record(out, key, rows):
    arrays = {k: np.stack([x[k] for x in rows]) for k in rows[0]}
    dest = out / (key + '.npz')
    tmp = dest.with_suffix('.tmp')
    with tmp.open('xb') as stream:
        np.savez(stream, **arrays)
    with np.load(tmp, allow_pickle=False) as data:
        check(set(data) == set(arrays) and all(
            array_digest(data[k]) == array_digest(v) for k, v in arrays.items()), 'Readback')
    tmp.rename(dest)


def run(out, phase, pins):
    import torch
    import transformers

    check(phase in ('first', 'reverse', 'corpus'), 'Phase')
    data = supply()
    docs = json.loads((data / 'docs.json').read_text())
    train = json.loads((data / 'train.json').read_text())[:32]
    panel = smoke(docs, train)
    expected = {}
    if phase == 'corpus':
        check(len(pins) == 4, 'Missing replay')
        for name, pin in zip(pins[::2], pins[1::2], strict=True):
            src = verify(ROOT / 'runs' / name, pin)
            note = json.loads((src / 'summary.json').read_text())
            check(note['phase'] == ('reverse' if expected else 'first')
                  and note['code'] == sha(Path(__file__)), 'Smoke inputs')
            replay = json.loads((src / 'witness.json').read_text())
            check(not expected or expected == replay, 'Cross process drift')
            expected = replay
        panel = dict(query=panel['query'][:32], document=docs)
    clock = time.monotonic()
    enc = Encoder()
    report = {}
    for role, texts in panel.items():
        order = range(len(texts))
        if phase == 'reverse':
            order = reversed(order)
        rows = []
        for j, i in enumerate(order):
            row, identity, witness = enc.row(role, texts[i])
            entry = [identity, witness, array_digest(*row.values())]
            key = role + ':' + sha256(texts[i].encode()).hexdigest()
            check(report.setdefault(key, entry) == entry, 'Duplicate mismatch')
            if key in expected:
                check(expected[key] == entry, 'Smoke replay drift')
            rows.append(row)
            if len(rows) == 256 or j == len(texts) - 1:
                record(out, f'{role}-{j // 256:04d}', rows)
                rows = []
                print(role, j + 1, round(time.monotonic() - clock, 2), flush=True)
    if phase != 'corpus':
        check(enc.counts['clipped'] >= 3 and enc.counts['duplicate'] >= 3, 'Stress')
    else:
        check(set(expected) - set(report) <= {
            role + ':' + sha256(t.encode()).hexdigest()
            for role, values in smoke(docs, train).items() for t in values[-5:]},
            'Missing real rows')
    save(out / 'witness.json', report)
    summary = dict(phase=phase, counts=dict(enc.counts), torch=str(torch.__version__),
                   numpy=np.__version__, transformers=transformers.__version__,
                   code=sha(Path(__file__)), model=MODEL, implementation=CODE,
                   witness=sha(out / 'witness.json'), peak=torch.cuda.max_memory_allocated())
    save(out / 'summary.json', summary)
    print(stable(summary))


if __name__ == '__main__':
    import torch

    with torch.inference_mode():
        run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
