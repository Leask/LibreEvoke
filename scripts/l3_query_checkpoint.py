"""Private, single-use TRAIN score checkpoint, not a launcher or approval.

A custodian supplies a trusted study root, package and frozen plan. Hold the
existing locks and enforce resources and stop signals outside both operations.
The supervisor and external waiter supply the terminal pins to the reducer.
"""

import json
import re
from typing import NamedTuple

import l3_query_ledgers as ledger
import l3_query_packets as private
import l3_query_sealed as sealed
from l3_query_frame import SIZES
from l3_query_grading import Group, Study
from l3_stage_wait import waited
from l3_supply import require
from l3_supply_run import encode, sha


VERSION = 'L3.4v'
FILES = ('claim.json', 'study.json', 'scores.bin', 'receipt.json')
LAYOUT = tuple((r, n) for r in ledger.ROLES for n in ledger.SPARSE + ledger.SYSTEMS)
MAX_STUDY = 32 << 20
MAX_BODY = 512 << 20


class Job(NamedTuple):
    run: str
    package: str
    plan: str

    def claim(self):
        require(re.fullmatch('tr34[0-9]{2}', self.run)
                and all(re.fullmatch('[a-f0-9]{64}', p) for p in self[1:]), 'Score job')
        return encode([VERSION, self]) + b'\n'


def _slot(root):
    results = root / 'results'
    require(results.is_dir() and results.resolve() == results, 'Study root')
    return results / 'train-scores'


def _scope(job, plan, study):
    require(type(plan) is ledger.Plan and type(study) is Study
            and plan.digest() == job.plan and study.digest() == plan.grading,
            'Unapproved scoring plan')
    for role, group in zip(ledger.ROLES, study[1:], strict=True):
        require(type(group) is Group and group.role == role and group.order == plan.order
                and len(group.topics) == len(group.roots) == len(group.rows) == SIZES[role],
                'Study coverage')


def _receipt(claim, plan, projection, sizes, pin):
    require(len(sizes) == len(LAYOUT) and all(type(s) is int and s > 0 for s in sizes)
            and sum(sizes) <= MAX_BODY, 'Ledger size')
    return dict(claim=sha(claim), plan=plan, study=sha(projection),
                sizes=sizes, ledger=pin)


def capture(root, job, plan, study, proof, roles, bank, offer, guard, **authority):
    """One write even if a later worker tries another run name or package."""
    guard()
    claim = job.claim()
    _scope(job, plan, study)
    projection = encode(study) + b'\n'
    require(len(projection) <= MAX_STUDY, 'Study size')
    slot = _slot(root)
    slot.mkdir(mode=0o700)
    private._sync(slot.parent)
    private._inventory(slot, ())
    private._write(slot / FILES[0], claim)
    guard()
    columns, pin = sealed.produce(root, proof, job.plan, study, roles, bank,
                                  offer, guard, **authority)
    guard()
    _scope(job, plan, study)
    require(ledger._root(job.plan, columns) == pin, 'Ledger pin')
    parts = [columns[role][name] for role, name in LAYOUT]
    sizes = list(map(len, parts))
    record = encode(_receipt(claim, plan, projection, sizes, pin)) + b'\n'
    require(len(record) <= private.MAX_RECORD, 'Record size')
    private._write(slot / FILES[1], projection)
    guard()
    private._write(slot / FILES[2], b''.join(parts))
    guard()
    private._write(slot / FILES[3], record)
    private._inventory(slot, FILES)
    guard()
    return sha(record)


def _study(raw):
    # Do not reconstruct truth from the traces: those are under test.
    def group(data):
        role, origin, order, topics, roots, rows = data
        pairs = tuple((tuple(ids), tuple(grades)) for ids, grades in rows)
        return Group(role, origin, order, tuple(topics), tuple(roots), pairs)

    fit, depth, general = json.loads(raw)
    return Study(tuple(fit), group(depth), group(general))


def recover(root, job, pins, guard):
    """Return exact inputs to reduce_ledgers, never reopen the original sources."""
    guard()
    claim = job.claim()
    require(type(pins) is private.Pins and all(re.fullmatch('[a-f0-9]{64}', p)
                                              for p in pins), 'Terminal pins')
    end = waited(root, job.run, pins.exit, pins.wait)
    require(type(end['code']) is int and type(end['supervisor']) is int
            and end['supervisor'] > 0 and end['package'] == job.package
            and end['claim'] == sha(claim) and end['receipt'] == pins.receipt,
            'Score terminal')
    slot = _slot(root)
    private._inventory(slot, FILES)
    require(private._read(slot / FILES[0], len(claim)) == claim, 'Score claim')
    record = private._read(slot / FILES[3], private.MAX_RECORD, exact=False)
    require(sha(record) == pins.receipt, 'Score receipt')
    meta = json.loads(record)
    projection = private._read(slot / FILES[1], MAX_STUDY, exact=False)
    sizes, pin = meta['sizes'], meta['ledger']
    parents, order, df, grading, queries, heads, beta = meta['plan']
    plan = ledger.Plan(parents, order, df, grading, tuple(queries),
                       tuple(map(tuple, heads)), beta)
    expected = _receipt(claim, plan, projection, sizes, pin)
    require(record == encode(expected) + b'\n', 'Score manifest')
    study = _study(projection)
    _scope(job, plan, study)
    guard()
    body = private._read(slot / FILES[2], sum(sizes))
    columns = {r: {} for r in ledger.ROLES}
    offset = 0
    for (role, name), size in zip(LAYOUT, sizes, strict=True):
        columns[role][name] = body[offset:offset + size]
        offset += size
    require(ledger._root(job.plan, columns) == pin, 'Ledger changed')
    private._inventory(slot, FILES)
    guard()
    return plan, job.plan, study, columns, pin
