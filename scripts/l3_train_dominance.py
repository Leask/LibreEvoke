"""Post hoc combinatorial bounds using the published L3.1 TRAIN audit only."""

import json
from pathlib import Path

from l3_query_grading import parents
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_audit import PINS
from l3_train_shells import AUDIT, SOURCE, source
from l3_train_terminal import CENSUS, IDENTITY, LEXICAL


ROOT = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
FIRST = '8a3cf260eae2ef0ecc2b38427111a7fec6f634a0a3fae9eaa818b171694c6494'


def counts(flags):
    errors = flags['strict_errors']
    single = flags['sae_correct'] + flags['lexical_correct']
    dominated = errors - single
    free = flags['simplex']
    require(flags['ties'] == 0 and 0 <= single <= errors
            and 0 <= flags['spectral'] <= flags['box'] <= free <= errors
            and all(flags[k + '_boundary'] == 0 for k in ('simplex', 'box', 'spectral')),
            'Expected strict opportunity bounds')
    # On an error and with positive alpha, channel-alone wins are disjoint.
    # Among free wins, remove every possible single-channel or narrow win.
    lower = {label: max(0, free - single - n) for label, n in (
        ('free', 0),
        ('free_not_spectral', flags['spectral']),
        ('free_not_box', flags['box']),
    )}
    return dict(errors=errors, single=single, dominated=dominated,
                intersection_at_least=lower,
                topics_at_least={k: (v + 3) // 4 for k, v in lower.items()})


def replay():
    raw = (ROOT / 'l3-1-first.json').read_bytes()
    require(sha(raw) == FIRST, 'Published first fit changed')
    first = json.loads(raw)
    policy = source(ROOT / 'l3-2-policy.json')
    witness = first['witness']
    require(witness['pin'] == AUDIT and witness['data']['parents'] == PINS,
            'Audit identity')
    for key, run in [('draw', 'ta3103'), ('features', 'tb3101'), ('fit', 'tc3101')]:
        item = first[key]
        require(item['receipt_sha'] == PINS[run] and item['receipt']['run'] == run
                and item['exit']['code'] == 0 and not item['exit']['cause'],
                'First fit provenance')
    # The published fit summary is not used as a byte-for-byte live receipt.
    draw, graph = parents(encode(first['draw']['receipt']) + b'\n',
                          (ROOT / 'l3-0-f3001.json').read_bytes())
    features = first['features']['receipt']
    data = features['result']
    require(sha(encode(features) + b'\n') == PINS['tb3101']
            and data['draw'] == PINS['ta3103'] and draw['parents']['tf'] == LEXICAL
            and data['model'] == IDENTITY['model'] and data['source'] == IDENTITY['source']
            and graph['order']['documents'] == IDENTITY['order']
            and draw['sources']['collection.tsv'] == IDENTITY['corpus']
            and set(data['files']) == {'block-0-32.npz', 'block-32-256.npz'}
            and sum(r['qnz'] for r in data['blocks']) == 256 * 64, 'FIT lineage')
    fit = first['fit']['receipt']['result']
    flags = witness['data']['opportunity']
    require(fit['scale']['alpha'] > 0. and fit['scale']['temperature'] > 0.
            and flags['strict_errors'] == 1024 * (1. - fit['baseline']['fine']['rate']),
            'Scope changed')
    return dict(
        inputs=dict(first=FIRST, audit=AUDIT, policy=SOURCE, census=CENSUS),
        baseline=fit['scale'], opportunity=flags, bounds=counts(flags),
        fold_scales={str(p['seed']): p['scales'] for p in policy['partitions']},
    )


if __name__ == '__main__':
    print(json.dumps(replay(), sort_keys=True, indent=2, allow_nan=False))
