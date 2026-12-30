"""Offline TRAIN reader handoff. No path discovery, text, calibration or launches.

The custodian authenticates original model, document and calibration terminals.
The scorer gets an independently frozen plan. The reducer must in turn receive
the successful scorer's receipt separately from the private ledger payload.
"""

from io import BytesIO
import json
from math import isfinite
from typing import NamedTuple

import numpy as np

from l3_dense_readout import Queries, SYSTEMS, score_roles
from l3_query_outcomes import analyze
from l3_query_vectors import Dense, Sparse, join, pin
from l3_rank_trace import Item
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_heads import ALPHA, LEARNED, SPARSE, score_columns
from l3_train_pairs import ARMS, SEEDS


ROLES = ('depth', 'general')
VERSION = 'L3.4i'


class Inputs(NamedTuple):
    role: str
    origin: str
    topics: tuple
    student: Sparse
    teacher: Dense

    def digest(self):
        return sha(encode([VERSION, self.role, self.origin, self.topics,
                           pin(self.student), pin(self.teacher)]))

    def signed(self):
        vectors = self.teacher.vectors
        queries = Queries(np.asarray(self.topics, dtype='<i4'), vectors,
                          sha(vectors), self.student.terms)
        return self.role, self.origin, queries


def bind(panel, student, teacher, *, sparse_pin, dense_pin):
    """Encoder custodian only. Validate before discarding the original texts."""
    join(panel, student, teacher, sparse_pin=sparse_pin, dense_pin=dense_pin)
    return Inputs(panel.role, panel.origin, panel.topics, student, teacher)


def head_pins(bank):
    """Called on the original validated bank, then again on the scoring copy."""
    expected = tuple(f'{s}-{p}-{a}' for s in SEEDS for p in (0, 1) for a in ARMS)
    w = bank.weights
    require(LEARNED == expected and SPARSE == ('frozen', *expected, 'sae', 'bm25')
            and bank.alpha == ALPHA and w.shape == (len(expected), 128, 128)
            and w.dtype.str == '<f8' and w.flags.c_contiguous, 'Ordered heads')
    return tuple((name, sha(w[i])) for i, name in enumerate(expected))


class Plan(NamedTuple):
    parents: str  # separately verified package, document and FIT receipts
    order: str  # from the authenticated lexical source, not inferred from row count
    semantic_df: str  # L3.6 tiles.df
    grading: str
    queries: tuple
    heads: tuple
    beta: float

    def digest(self):
        require(type(self.beta) is float and isfinite(self.beta) and self.beta > 0.,
                'Locked calibration')
        require(len(self.queries) == 2 and all(
            type(x) is str and len(x) == 64 and len(bytes.fromhex(x)) == 32
            for x in (self.parents, self.order, self.semantic_df, self.grading, *self.queries)
        ), 'Plan pins')
        return sha(encode([VERSION, ALPHA, self]))


def _inputs(plan, expected, study, roles, bank):
    require(plan.digest() == expected and plan.grading == study.digest(), 'Scoring plan')
    require(head_pins(bank) == plan.heads, 'Head assignment')
    for role, group, x, digest in zip(ROLES, study[1:], roles, plan.queries, strict=True):
        require(x.role == group.role == role and x.origin == group.origin
                and group.order == plan.order and x.topics == group.topics
                and x.student.source == x.teacher.source and x.digest() == digest,
                'Role projection')
        n = len(x.topics)
        require(all(len(a) == n for a in (x.student.terms, x.student.keys,
                    x.student.weights, x.student.vectors, x.student.ties,
                    x.teacher.vectors, x.teacher.lengths, group.rows)), 'Role coverage')


def visits(df, lexical, student, i):
    """Whole-list lengths, not the reader's tile counters or the shared totals."""
    keys, weights = student.keys[i], student.weights[i]
    sem = int(df[keys[weights > 0]].sum(dtype=np.int64))
    cols = lexical.columns(student.terms[i])
    ptr = lexical.post.indptr
    lex = int((ptr[cols + 1] - ptr[cols]).sum(dtype=np.int64))
    return sem, lex


def _check(name, row, work):
    sem, lex = work
    require(row.get('semantic_visits', 0) == (0 if name in (*SYSTEMS, 'bm25') else sem)
            and row['lexical_visits'] == (0 if name in ('sae', 'dense') else lex),
            'Independent DF work')
    require(set(row['ties']) == {'10', '50', '100', '1000'} and row['trace'],
            'Incomplete ledger')
    if name == 'frozen' or name in LEARNED:
        require(all(isfinite(row[k]) and row[k] >= 0 for k in ('transport', 'relative_l2')),
                'Drift fields')


def _columns(group, names, rows, costs, parent):
    # Capture the native reader order before building any topic dictionary.
    buffers = {}
    for name in names:
        header = encode([VERSION, parent, group.role, name])
        buffers[name] = BytesIO()
        buffers[name].write(header + b'\n')
    for topic, (ordinal, results), work in zip(group.topics, rows, costs, strict=True):
        require(topic == ordinal, 'Producer topic')
        for name, (source, row) in zip(names, results, strict=True):
            require(name == source, 'Reader column')
            _check(name, row, work)
            buffers[name].write(encode([ordinal, row]) + b'\n')
    return {k: f.getvalue() for k, f in buffers.items()}


def _root(parent, columns):
    require(set(columns) == set(ROLES), 'Reader roles')
    pins = []
    for role in ROLES:
        data = columns[role]
        require(set(data) == set(SPARSE + SYSTEMS), 'Ledger inventory')
        for name in SPARSE + SYSTEMS:
            raw = data[name]
            require(type(raw) is bytes and raw.startswith(
                encode([VERSION, parent, role, name]) + b'\n'), 'Column identity')
            pins.append((role, name, sha(raw)))
    return sha(encode([VERSION, parent, pins]))


def produce(plan, expected, study, roles, bank, index, lexical, corpus, stream, guard):
    """Return both private column sets and a separate terminal digest only at EOF."""
    guard()
    _inputs(plan, expected, study, roles, bank)
    require(plan.order == index.order == corpus.order and
            index.n == lexical.post.shape[0] == len(corpus.slot), 'Corpus alignment')
    df = index.frequencies()
    require(sha(df.astype('<i8')) == plan.semantic_df, 'Document DF')

    def sparse(x, group):
        for i, (topic, (ids, grades)) in enumerate(zip(x.topics, group.rows, strict=True)):
            guard()
            raw = score_columns(bank, index, lexical, plan.order, x.student.row(i),
                                x.student.terms[i], ids, grades, trace=True)
            yield topic, raw

    costs, columns = {}, {}
    for x, group in zip(roles, study[1:], strict=True):
        cost = [visits(df, lexical, x.student, i) for i in range(len(x.topics))]
        costs[x.role] = cost
        columns[x.role] = _columns(group, SPARSE, sparse(x, group), cost, expected)

    def checked_blocks():
        for block in stream:
            guard()
            yield block

    signed = score_roles(corpus, checked_blocks(), study, *(x.signed() for x in roles),
                         lexical, study_pin=plan.grading, lexical_order=plan.order,
                         beta=plan.beta)
    for group, run in zip(study[1:], signed, strict=True):
        rows = ((i, row.items()) for i, row in run)
        columns[group.role].update(_columns(group, SYSTEMS, rows, costs[group.role], expected))
    guard()
    return columns, _root(expected, columns)


def _read(group, columns, names, guard):
    rows = [(i, {}) for i in group.topics]
    for name in names:
        guard()
        stream = BytesIO(columns[name])
        next(stream)  # already validated by _root
        for (topic, target), raw in zip(rows, stream, strict=True):
            ordinal, row = json.loads(raw)
            require(type(ordinal) is int and ordinal == topic, 'Column order')
            row['trace'] = tuple(Item(i, g, tuple(c)) for i, g, c in row['trace'])
            row['ties'] = {k: tuple(v) for k, v in row['ties'].items()}
            target[name] = row
    return rows


def restore(plan, expected, study, columns, receipt, guard):
    """Verify every stream before parsing outcomes, not after a model decision."""
    guard()
    require(plan.digest() == expected and study.digest() == plan.grading, 'Grading plan')
    require(_root(expected, columns) == receipt, 'Producer receipt')
    return tuple(tuple(_read(g, columns[g.role], names, guard) for names in (SPARSE, SYSTEMS))
                 for g in study[1:])


def reduce_ledgers(plan, expected, study, columns, receipt, guard):
    depth, general = restore(plan, expected, study, columns, receipt, guard)
    return analyze(study, plan.grading, depth, general, guard)
