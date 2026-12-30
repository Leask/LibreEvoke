"""L3.13. Is D192 invariant to document batch geometry? CPU, authored rows only."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from l3_supply import require
from l3_train_corpus import bind, document_codes
from l3_train_replay import Replay
from l3_visibility import CONTENT, payload, raw_inputs


SIZES = (11, 27, 58, 119, 377, 461, 506, 509)
PROSE = (
    'A clock in the west gallery marks each hour. The east gallery has a brass bell. ',
    '書店把新到的地圖放進木櫃，舊地圖依照出版年份排在靠窗的架子上。',
)
PINS = {
    'l3_train_features.py': '308a02f5c0052114ffa6d7d58e4708f5996502c771f1604ba94e7678ac7bb32f',
    'l3_train_corpus.py': '9e32c54cf34d2c895b22f246995735b9957cbff831764813ec4b826595b3c5a4',
}


def radius(delta, k=64):
    """Sharp max |q @ delta| for q >= 0, ||q|| <= 1, at most k nonzeros."""
    x = np.asarray(delta, dtype=np.float64)
    require(x.ndim == 1 and x.size and np.isfinite(x).all()
            and type(k) is int and k > 0, 'Difference')
    best = 0.
    for d in (x, -x):
        indices = np.argsort(-d, kind='stable')[:k]
        positive = np.maximum(d[indices], 0.)
        size = float(np.linalg.norm(positive))
        if size:
            witness = positive / size
            require(np.isclose(witness @ d[indices], size, rtol=1.e-12, atol=0.),
                    'Radius witness')
        best = max(best, size)
    return best


@dataclass
class Block:
    tokens: list
    csr: dict
    traces: dict

    def replay(self, audit):
        side = dict(count=len(self.tokens), postings=len(self.csr['keys']),
                    tokens=bind(self.tokens), fresh=len(set(self.tokens)), reused=0)
        audit.accept(side, self.tokens, self.csr['ptr'], self.csr['keys'], self.csr['weights'])

    def prefix(self, n):
        require(0 < n <= len(self.tokens), 'Prefix')
        ptr = self.csr['ptr'][:n + 1]
        subset = {k: self.csr[k][:ptr[-1]] for k in ('keys', 'weights')}
        return Block(self.tokens[:n], dict(ptr=ptr, **subset), self.traces)

    def rows(self):
        a = self.csr
        for i, token in enumerate(self.tokens):
            span = slice(a['ptr'][i], a['ptr'][i + 1])
            yield token, (a['keys'][span], a['weights'][span])


def compare(ref, trials):
    """Replay the actual packed rows, keeping duplicates in the reference."""
    audit = Replay({})
    ref.replay(audit)
    base = dict(ref.rows())
    seen = set()
    counts = dict(backbone=0, transferred=0, pool=0, support=0, amplitude_only=0)
    worst = absolute = relative = 0.
    changed = []
    signature = sha256()
    for block in trials:
        block.replay(audit)
        for token, (keys, values) in block.rows():
            require(token in base and token not in seen, 'Unexpected contrast row')
            seen.add(token)
            for stage in ('backbone', 'transferred', 'pool'):
                counts[stage] += int(ref.traces[token][stage] != block.traces[token][stage])
            k, v = base[token]
            same = np.array_equal(k, keys)
            counts['support'] += int(not same)
            counts['amplitude_only'] += int(same and not np.array_equal(v, values))
            joint = np.union1d(k, keys)
            delta = np.zeros(len(joint))
            delta[np.searchsorted(joint, k)] = v
            other = np.zeros_like(delta)
            other[np.searchsorted(joint, keys)] = values
            scale = np.maximum(delta, other)
            delta -= other
            take = delta != 0
            if take.any():
                changed.append(dict(length=len(token) // 4, keys=int(take.sum())))
                signature.update(sha256(token).digest())
                signature.update(int(take.sum()).to_bytes(4, 'little'))
                signature.update(joint[take].astype('<u2').tobytes())
                signature.update(delta[take].astype('<f8').tobytes())
                absolute = max(absolute, float(abs(delta).max()))
                relative = max(relative, float((abs(delta) / scale).max()))
            worst = max(worst, radius(delta))
    require(seen and counts['support'] == audit.stats['support_drift']
            and counts['amplitude_only'] == audit.stats['amplitude_drift']
            and audit.stats['duplicates'] == len(seen) + len(ref.tokens) - len(base),
            'Contrast replay')
    require(len(changed) == counts['support'] + counts['amplitude_only'], 'Code differences')
    return dict(rows=len(seen), changed=counts, max_unit_score_radius=worst,
                changed_rows=changed, max_abs=absolute, max_relative=relative,
                delta_sha256=signature.hexdigest() if changed else None)


def examples(tok):
    raw = raw_inputs(tok, [s * 64 for s in PROSE])
    require(all(len(x) > CONTENT for x in raw), 'Authored length')
    ids = [raw[i % 2][:n] for i, n in enumerate(SIZES)]
    rows = [payload(x, 'document') for x in ids]
    alias = payload(ids[-1] + ids[0], 'document')
    require(alias == rows[-1] and len(set(rows)) == len(rows), 'Alias')
    return rows, alias


def observe(model, tokens, pad=0):
    """Intercept only the diagnostic padding. Leave native batching untouched."""
    import torch
    from l3_train_features import batch

    traces = {}

    def observe_batch(fresh):
        require(fresh == list(dict.fromkeys(tokens)), 'Fresh input order')
        sizes = [len(token) // 4 for token in fresh]
        hidden, transferred, pooled = [], [], []

        def forward(input_ids, attention_mask, task):
            if pad:
                extra = pad - input_ids.shape[1]
                require(extra > 0 and pad <= 512 and task == 'document', 'Padding')
                input_ids = torch.nn.functional.pad(input_ids, (0, extra), value=4)
                attention_mask = torch.nn.functional.pad(attention_mask, (0, extra))
            out = model(input_ids=input_ids, attention_mask=attention_mask, task=task)
            pooled.append(out['sentence_embedding'])
            return out

        def backbone(_, __, out):
            hidden.append(out.last_hidden_state)

        def head(_, args):
            transferred.append(args[0])

        h = model.backbone.register_forward_hook(backbone)
        t = model.head.register_forward_pre_hook(head)
        try:
            result = batch(forward, 'document', fresh, torch.empty(0))
        finally:
            h.remove()
            t.remove()
        require(len(hidden) == len(pooled) == 1 and sum(map(len, transferred)) == sum(sizes)
                and all(len(x) == min(2048, sum(sizes) - 2048 * i)
                        for i, x in enumerate(transferred)), 'Tap geometry')
        rows = torch.cat(transferred).split(sizes)

        def fingerprint(x):
            require(torch.isfinite(x).all(), 'Nonfinite tap')
            return sha256(x.float().numpy().tobytes()).digest()

        for i, tok in enumerate(fresh):
            traces[tok] = dict(backbone=fingerprint(hidden[0][i, :sizes[i]]),
                               transferred=fingerprint(rows[i]), pool=fingerprint(pooled[0][i]))
        return result

    csr, fresh = document_codes(tokens, {}, observe_batch)
    require(fresh == len(traces) == len(set(tokens)), 'Packed inputs')
    return Block(tokens, csr, traces)


def experiment(model, tok):
    rows, alias = examples(tok)
    base = observe(model, rows + [alias])
    repeated = compare(base, [observe(model, rows)])
    require(not any(repeated['changed'].values()), 'Unstable repetition')
    short = observe(model, rows[:4])
    padded = observe(model, rows[:4], 512)
    result = dict(
        repeat=repeated, reverse=compare(base, [observe(model, rows[::-1])]),
        singleton=compare(base, [observe(model, [row]) for row in rows]),
        pad_only=compare(short, [padded]), add_neighbors=compare(base, [padded]),
        native_short=compare(base, [short]),
    )
    return dict(inputs=bind(base.tokens), positions=len(base.tokens),
                encodings=len(base.traces), lengths=[len(x) // 4 for x in rows],
                positive=[len(k) for _, (k, _) in base.rows()], contrasts=result)


def wide_inputs(tok):
    rows, _ = examples(tok)
    raw = raw_inputs(tok, [s * 64 for s in PROSE])
    shared = rows[:4] + [payload(raw[i % 2][:n], 'document')
                         for i, n in enumerate((72, 93, 113))]

    def tail(language, n):
        # The Chinese short prefix at offset zero is already shared row four.
        return payload(raw[language][1:n + 1], 'document')

    return shared, tail


def eight_wide(model, tok):
    shared, tail = wide_inputs(tok)

    def run(language, n, pad=0):
        inputs = shared + [tail(language, n)]
        require(len(set(inputs)) == 8 and sum(map(len, inputs)) <= 2048 * 4, 'Wide layout')
        result = observe(model, inputs, pad)
        result.replay(Replay({}))
        return result.prefix(7)

    short, long = run(0, 119), run(0, 509)
    short_zh, long_zh = run(1, 119), run(1, 509)
    padded = run(0, 119, 512)
    return dict(
        short_neighbor=compare(short, [short_zh]), long_neighbor=compare(long, [long_zh]),
        change_width_en=compare(short, [long]), change_width_zh=compare(short_zh, [long_zh]),
        pad_only=compare(short, [padded]), pad_vs_native=compare(long, [padded]),
    )


def cache_effect(tokens, encode):
    """Keep all nine positions. Vary only which prior row is already present."""
    require(len(set(tokens)) == len(tokens) == 9, 'Cache layout')
    prior = {}
    results = {}

    def run(slot):
        cache = {tokens[slot]: prior[tokens[slot]]} if slot is not None else {}
        pending = []

        def predict(rows):
            pending.extend(rows)
            out = encode(rows)
            if slot is None:
                for t, k, v in zip(rows, out['keys'], out['weights'], strict=True):
                    prior[t] = (k.copy(), v.copy())
            return out

        data, fresh = document_codes(tokens, cache, predict)
        require(pending == [t for t in tokens if t not in cache] and fresh == len(pending),
                'Pending order')
        packed = {}
        for token, (k, v) in cache.items():
            live = v > 0
            packed[token] = k[live].astype('<u2').tobytes(), v[live].astype('<f2').tobytes()
        audit = Replay(packed)
        side = dict(count=len(tokens), postings=len(data['keys']), tokens=bind(tokens),
                    fresh=fresh, reused=len(cache))
        audit.accept(side, tokens, data['ptr'], data['keys'], data['weights'])
        require(audit.restored == set(cache), 'Restore')
        return list(Block(tokens, data, {}).rows())

    ref = run(None)
    for slot in (7, 8):
        changes = []
        for i, ((t, (k, v)), (u, (a, b))) in enumerate(zip(ref, run(slot), strict=True)):
            require(t == u == tokens[i], 'Cache order')
            if not np.array_equal(k, a):
                changes.append(dict(position=i + 1, support=True))
            elif not np.array_equal(v, b):
                changes.append(dict(position=i + 1, support=False, keys=int((v != b).sum()),
                                    max_abs=float(abs(v.astype(np.float64) - b).max())))
        results[str(slot + 1)] = changes
    return dict(inputs=bind(tokens), changes_by_hit=results)


def main(folder, source):
    import torch
    import transformers
    from l3_coupled_probe import MULTI, SOURCE, digest
    from l3_query_origin import load

    require(all(digest(Path(__file__).with_name(k)) == v for k, v in PINS.items()), 'Source')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(31011)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load(folder, source)
    require(model.settings['head_chunk_size'] == 2048, 'Head chunks')
    with torch.inference_mode():
        result = experiment(model, tok)
        result['eight_wide'] = eight_wide(model, tok)
        from l3_train_features import batch
        shared, tail = wide_inputs(tok)
        rows = shared + [tail(0, 509), tail(0, 119)]
        result['cache'] = cache_effect(rows, lambda x: batch(model, 'document', x, torch.empty(0)))
    return dict(model=MULTI, source=SOURCE, batch=PINS, torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__,
                device='cpu', backbone=str(model.backbone.dtype), result=result)


if __name__ == '__main__':
    print(json.dumps(main(*map(Path, sys.argv[1:])), sort_keys=True, allow_nan=False))
