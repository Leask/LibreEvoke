"""Aggregate supplements, never a launcher or a substitute for the external gates.

The caller holds the CPU lock, checks successful parent exits and reviewed
pins, and obtains the prepared inputs from j3002.prepare(score_pin) once.
"""

import hashlib
import json
import re

import numpy as np

from l3_admission import replay as admission
from l3_joint_run import STAGE
from l3_judgment_gap import PAIRS, replay as sensitivity
from l3_paired import paired
from l3_reference_crosscheck import JOINT
from l3_target_credit import replay as recovery, same
from l3_verify import REFERENCE


DATA = {'topics.jsonl', 'stats.json'}
FILES = DATA | {'lock.json', 'receipt.json', 'done.json'}
SUMMARY = dict(topics=531, positives=961, groups=243, development_only=True, trained=False)


def ledger(folder, score_pin, joint_pin):
    if (not all(re.fullmatch('[0-9a-f]{64}', p) for p in (score_pin, joint_pin))
            or folder.name != 'j3002' or folder.resolve() != folder
            or {p.name for p in folder.iterdir()} != FILES):
        raise ValueError('Wrong journal or pins')

    def read(name, pin=None):
        path = folder / name
        if name not in FILES or not path.is_file() or path.is_symlink():
            raise ValueError('Not a regular journal member')
        raw = path.read_bytes()
        if name != 'done.json' and hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError('Journal digest: ' + name)
        return raw

    if json.loads(read('done.json')) != {'receipt': joint_pin}:
        raise ValueError('Completion')
    doc = json.loads(read('receipt.json', joint_pin))
    lock = json.loads(read('lock.json', doc['lock']))
    expected = dict(run='j3002', stage=STAGE, parent=score_pin, package=JOINT, reference=REFERENCE)
    if (not all(lock.get(k) == v for k, v in expected.items())
            or not all(doc.get(k) == v for k, v in lock.items())
            or doc['summary'] != SUMMARY or set(doc['files']) != DATA):
        raise ValueError('Journal ancestry')
    items = read('topics.jsonl', doc['files']['topics.jsonl'])
    rows = [json.loads(line) for line in items.splitlines()]
    if (not items.endswith(b'\n') or len(rows) != 531
            or sum(len(r['positives']) for r in rows) != 961):
        raise ValueError('Journal population')
    return rows, json.loads(read('stats.json', doc['files']['stats.json']))


def bundle(prepared, records, stats):
    groups, draws = prepared[-2:]
    if (len(groups) != 531 or len(set(groups)) != 243 or len(records) != 531
            or sum(len(row['positives']) for row in records) != 961):
        raise ValueError('Wrong population')
    np.testing.assert_array_equal(draws, np.random.default_rng(28201).integers(243, size=(4096, 243)))
    credit = recovery(prepared, records)
    overlap = {str(k): paired(records, groups, draws, k) for k in (10, 100)}
    stress = sensitivity(prepared)
    for a, b in PAIRS:
        for k, metric in ((10, 'ndcg10'), (100, 'recall100')):
            old = stats[b + str(k)]
            cell = stress[a + '_minus_' + b][metric]['observed']
            same([cell['mean'], *cell['ci']], [old['net']['mean'], *old['net']['ci']])
            if b == 'Token':
                for key, part in credit.items():
                    if key.startswith(str(k) + '_'):
                        same(part['opportunity']['mean'], old['opportunity']['mean'])
                for part in overlap[str(k)].values():
                    same(sum(x['mean'] for x in part['categories'].values()), old['opportunity']['mean'])
    result = dict(credit=credit, overlap=overlap, sensitivity=stress,
                  admission=admission(prepared, records, stats))
    json.dumps(result, allow_nan=False)
    return result
