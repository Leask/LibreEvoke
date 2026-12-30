"""Read only an independently approved coefficient, never the FIT rows."""

import json
import math

from l3_query_ledgers import Plan, head_pins
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_terminal import LEXICAL
from l3_wemm_stream import teacher_key


def encoder_key(meta):
    """Allow a fresh probe time, not a different runtime, role or prompt."""
    require(meta['role'] == 'query' and meta['prompt'] == 'processor(text=text)',
            'Teacher query role')
    return sha(encode([meta['role'], meta['prompt'], meta['markers'],
                       teacher_key(meta['upstream_warmup'])]))


def approved(raw, *, accepted, inputs, seal, order):
    """Use before any development projections. Pins come from the supervisor."""
    require(type(raw) is bytes and sha(raw) == accepted, 'Frozen receipt')
    row = json.loads(raw)
    require(raw == encode(row) + b'\n' and row['version'] == 'L3.4j'
            and row['inputs'] == inputs and row['seal'] == seal
            and row['order'] == order and row['topics'] == 256
            and row['positions'] == 1280 and 1 <= row['slots'] <= 1280, 'FIT scope')
    item = row['primary']
    d, b, beta = (item[k] for k in ('dense_energy', 'bm25_energy', 'beta'))
    require(all(type(v) is float and math.isfinite(v) and v > 0. for v in (d, b, beta))
            and beta == math.sqrt(d / b), 'Frozen scale')
    return row


def plan(raw, *, accepted, inputs, seal, order, parents, sparse, study, roles, encoders, bank):
    """Caller verifies the parent terminals and each role's separate encoder exit."""
    row = approved(raw, accepted=accepted, inputs=inputs, seal=seal, order=order)
    require(sparse['order'] == order and sparse['lexical_pin'] == LEXICAL
            and sparse['scored'] is False, 'Sparse acceptance')
    queries = []
    for role, group, x, encoder in zip(('depth', 'general'), study[1:], roles,
                                        encoders, strict=True):
        require(group.order == order and x.role == group.role == role
                and x.topics == group.topics and x.origin == group.origin == row['origin']
                and encoder_key(encoder) == row['encoder'], 'Scoring provenance')
        queries.append(x.digest())
    context = sha(encode(['L3.4j', parents, accepted, inputs, seal, sha(encode(sparse))]))
    frozen = Plan(context, order, sparse['tiles']['df'], study.digest(), tuple(queries),
                  head_pins(bank), row['primary']['beta'])
    frozen.digest()
    return frozen
