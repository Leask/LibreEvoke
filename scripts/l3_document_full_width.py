"""L3.15: native document geometry at the only possible repeat width."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from l3_document_batch import Block, PINS, PROSE, compare, observe, wide_inputs
from l3_supply import require
from l3_train_corpus import bind
from l3_train_replay import Replay
from l3_visibility import CONTENT, payload, raw_inputs

CENSUS = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'
SOURCES = {
    **PINS,
    'l3_document_batch.py': '0159316539b16a60f7db00c43e703a724683879248d45a57eb5a60499d165854',
    'l3_train_replay.py': '537765c90f0cdcd70db85a23fef86351396590da85b75189dc337301135047f9',
}
ARMS = {
    'repeat': ('ABCDEFGH', 1536),
    'middle': ('ABCFDEGH', 1792),
    'one_before': ('ABCEFDGH', 2047),
    'on': ('ABCEGDFH', 2048),
    'one_after': ('ABCFGDEH', 2049),
    'neighbors': ('ABCGEDFH', 2048),
    'four': ('ABCD', 1536),
    'single': ('D', 0),
}


def collision_width(document):
    """An unclipped collision would invalidate the full-width deduction."""
    stats = document['stats']['student']
    n = stats['duplicates']
    require(stats['raw_duplicates'] == 0 and 0 < n <= stats['truncated']
            and document['replay']['comparisons']['student'] == [0, n],
            'Unverified truncation-only collisions')
    return dict(positions=stats['records'], excess=n, width=CONTENT + 3)


def accounting(stats):
    """Bounds for a completed, authenticated Replay. Never changes admission."""
    n, local = stats['duplicates'], stats['local_aliases']
    extra_hits = stats['reused'] - stats['restored']
    repeat = n - local - extra_hits
    changed = stats['support_drift'] + stats['amplitude_drift']
    lo = max(int(changed > 0), changed - local)
    hi = min(repeat, changed)
    require(all(type(stats[k]) is int and stats[k] >= 0 for k in (
        'positions', 'duplicates', 'fresh', 'reused', 'restored',
        'local_aliases', 'support_drift', 'amplitude_drift'))
        and stats['positions'] == stats['fresh'] + stats['reused'] + local
        and 0 <= repeat <= stats['fresh'] and extra_hits >= 0 and lo <= hi
        and (not stats['reused'] or stats['restored'])
        and (local + repeat == 0 or stats['fresh'] > repeat), 'Excess accounting')
    return dict(extra_prior_hits=extra_hits, aliases=local, repeated_forwards=repeat,
                changed_positions=changed, changed_forward_rows=[lo, hi])


def authored(raw):
    require(len(raw) == 2 and all(len(ids) > CONTENT for ids in raw), 'Authored inputs')
    tokens = [payload(ids[start:], 'document') for start in (0, 1) for ids in raw]
    tokens.extend(payload(raw[i % 2][:n - 3], 'document')
                  for i, n in enumerate((255, 256, 257, 511)))
    require(len(set(tokens)) == 8, 'Distinct inputs')
    return dict(zip('ABCDEFGH', tokens, strict=True))


def layout(rows, order, expected):
    sizes = [len(rows[c]) // 4 for c in order]
    offset = sum(sizes[:order.index('D')])
    require(order in ('D', 'ABCD') or (sorted(order) == list('ABCDEFGH')
                                      and sum(sizes) == 3327), 'Fixed geometry')
    require(max(sizes) == sizes[order.index('D')] == 512 and offset == expected,
            'Target offset')
    return dict(order=order, offset=offset, live=sum(sizes),
                split=offset < 2048 < offset + 512)


def select(block, targets):
    """Extract measured rows only AFTER the full native forward and replay."""
    data = dict(block.rows())
    require(len(data) == len(block.tokens) and targets
            and len(set(targets)) == len(targets), 'Distinct selection')
    keys, weights = zip(*(data[token] for token in targets), strict=True)
    ptr = np.cumsum([0, *map(len, keys)], dtype=np.int32)
    csr = dict(ptr=ptr, keys=np.concatenate(keys), weights=np.concatenate(weights))
    return Block(targets, csr, block.traces)


def experiment(model, tok):
    rows = authored(raw_inputs(tok, [s * 64 for s in PROSE]))
    base = observe(model, list(rows.values()))
    results = {}
    for name, (order, expected) in ARMS.items():
        info = layout(rows, order, expected)
        trial = observe(model, [rows[c] for c in order])
        audit = Replay({})
        base.replay(audit)
        trial.replay(audit)
        require(audit.stats['duplicates'] == len(order), 'Full replay')
        full = [rows[c] for c in 'ABCD' if c in order]
        target = [rows['D']]
        common = compare(select(base, full), [select(trial, full)])
        primary = compare(select(base, target), [select(trial, target)])
        if name == 'repeat':
            require(not any(compare(base, [trial])['changed'].values()), 'Unstable reference')
        results[name] = dict(**info, full=common['changed'], target=primary['changed'],
                             max_unit_score_radius=common['max_unit_score_radius'],
                             max_abs=common['max_abs'], delta_sha256=common['delta_sha256'])
    shared, tail = wide_inputs(tok)
    short = observe(model, shared + [tail(0, 119)])
    long = observe(model, shared + [tail(0, 509)])
    control = compare(short.prefix(7), [long.prefix(7)])
    require(control['changed_rows'] == [dict(length=122, keys=4)]
            and not control['changed']['support'], 'Missing positive control')
    return dict(inputs=bind(base.tokens), arms=results, positive_control=control)


def main(folder, source):
    import torch
    import transformers
    from l3_coupled_probe import MULTI, SOURCE, digest
    from l3_query_origin import load

    here = Path(__file__).resolve()
    path = here.parents[1] / 'docs/research-sae/reports/l3-0-f3001.json'
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == CENSUS, 'Census')
    census = json.loads(raw)
    pins = dict(SOURCES)
    for name in ('l3_visibility.py', 'l3_visibility_scan.py'):
        pins[name] = census['code'][name]
    require(all(digest(here.with_name(k)) == v for k, v in pins.items()), 'Sources')
    geometry = collision_width(census['document'])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(31011)
    model, tok = load(folder, source)
    require(model.settings['head_chunk_size'] == 2048 and geometry['width'] == 512
            and model.backbone.dtype == torch.float32, 'Model geometry')
    with torch.inference_mode():
        result = experiment(model, tok)
    return dict(model=MULTI, source=SOURCE, files=pins, script=digest(here),
                torch=str(torch.__version__), transformers=transformers.__version__,
                numpy=np.__version__, device='cpu', census=CENSUS,
                geometry=geometry, result=result)


if __name__ == '__main__':
    print(json.dumps(main(*map(Path, sys.argv[1:])), sort_keys=True, allow_nan=False))
