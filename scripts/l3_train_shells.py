"""Descriptive crossing ledger from the published L3.2 TRAIN receipt only."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l3_train_audit import PINS, require
from l3_train_policy import SEEDS, STEPS


SOURCE = '573c976ab980f662ef40a9cdc120d9a423f361fb8cf91527a431d875136fc870'
POLICY = 'f17066bc96f0a46f77e3d68dd0d79720e20d94799257210fcc0e20531cc7fecc'
AUDIT = 'c13e399673cde29a426ef214dd71a27348e9becd3cf1641666db8b983a4bf6d1'
LABELS = ('noop', 'tiny', 'medium', 'large')


def source(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == SOURCE)
    doc = json.loads(raw)
    receipt = doc['verified']['receipt']
    require(doc['equal_result'] and receipt['run'] == 'tp3202' and receipt['exit'] == 0)
    for module, pin in [('l3_train_policy', POLICY), ('l3_train_audit', AUDIT)]:
        require(receipt['pins'][module] == pin)
        require(sha256(Path(__file__).with_name(module + '.py').read_bytes()).hexdigest() == pin)
    result = receipt['result']
    require(result['inputs'] == {k: PINS[k] for k in ('ta3103', 'tb3101')})
    require(tuple(row['seed'] for row in result['partitions']) == SEEDS)
    require(tuple(STEPS) == (0., 1 / 64, 1 / 8, 1 / 4))
    return result


def half_units(x):
    rounded = np.rint(2 * x) / 2
    require(np.allclose(x, rounded, atol=1e-8, rtol=0))
    return rounded


def fixed(result):
    arms = [result['arms'][name] for name in LABELS]
    counts = np.array([[x['gained'], x['harmed']] for x in arms])
    require(counts.shape == (4, 2, 2))
    require(np.allclose(counts[:, 0] - counts[:, 1], [x['net'] for x in arms]))
    counts = half_units(counts * len(SEEDS))
    require(not counts[0].any() and (np.diff(counts, axis=0) >= 0).all())
    require((counts.sum(axis=1) <= len(SEEDS) * 1024).all())
    gaps = np.array([result['contrasts'][name]['by_seed'] for name in LABELS])
    require(gaps.shape == (4, len(SEEDS)))
    net = half_units((gaps[0] - gaps) * 2048)
    require(np.array_equal(net.sum(1), (counts[:, 0] - counts[:, 1]).sum(1)))
    return counts, net


def ledger(result):
    counts, net = fixed(result)
    gain, harm = counts.sum(axis=2).T
    width = np.diff(STEPS)
    lower = np.cumsum(width * (gain[:-1] - harm[1:]))
    upper = np.cumsum(width * (gain[1:] - harm[:-1]))
    shells = []
    for i, delta in enumerate(np.diff(counts, axis=0)):
        shells.append(dict(
            start=float(STEPS[i]), end=float(STEPS[i + 1]),
            gained=delta[0].tolist(), harmed=delta[1].tolist(),
            net_by_seed=(net[i + 1] - net[i]).tolist(),
            mean_uniform_from_zero=[
                float(x[i] / (len(SEEDS) * STEPS[i + 1])) for x in (lower, upper)
            ],
        ))
    return dict(
        source_sha256=SOURCE, run='tp3202', partition_seeds=list(SEEDS),
        units='gained/harmed pooled by [fine, coarse]; net per partition; uniform bounds per 2048',
        shells=shells, fixed_net_by_seed=net.tolist(),
    )


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
    print(json.dumps(ledger(source(base / 'l3-2-policy.json')), allow_nan=False))
