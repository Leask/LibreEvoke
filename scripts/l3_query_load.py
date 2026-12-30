"""Work, not latency, for an already authenticated L3.4 TRAIN comparison."""

import math

import numpy as np

import l3_dense_readout as dense
import l3_query_ledgers as reader
from l3_stream import ATOMS
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_heads import LEARNED, SPARSE


WIDTH = 4096


def geometry(rows, slots, sizes, width=WIDTH):
    """Count the two role-local matrix loops, not a joined or padded batch."""
    require(len(sizes) == 2 and all(type(n) is int and n > 0 for n in
                                   (rows, slots, *sizes, width)) and slots <= rows, 'Layout')
    tiles = math.ceil(slots / dense.TILE)
    batches = sum(math.ceil(k / dense.BATCH) for k in sizes)
    questions = sum(sizes)
    return dict(questions=questions, positions=rows, slots=slots, width=width,
                sparse_positions=rows * questions * len(SPARSE),
                signed_positions=rows * questions * len(dense.SYSTEMS),
                signed_merges=tiles * questions * len(dense.SYSTEMS),
                tiles=tiles, batches=batches, multiplies=batches * tiles,
                dots=slots * questions, dot_flops=2 * slots * questions * width,
                input_bytes=slots * width * 4, logical_operand_bytes=slots * width * 8 * batches)


def postings(semantic, lexical):
    """Scalar score contributions vs. one traversal per shared reader."""
    hybrids = len(LEARNED) + 1
    # SAE is copied from pre-lexical frozen, not accumulated separately.
    return dict(semantic=semantic, lexical=lexical, traversed=semantic + 2 * lexical,
                semantic_products=hybrids * semantic,
                lexical_additions=(hybrids + 2) * lexical)


def bound(reference, summary, seal, mapping):
    """Caller supplies the inventory mapping pins independently of the reader."""
    require(sha(encode(summary)) == seal and reference.order == summary['order']
            and reference.vectors == tuple(summary['vectors'])
            and reference.mapping == mapping and len(reference.slot) == summary['rows']
            and len(reference.first) == summary['slots'], 'Reference binding')
    return len(dense.recurring(reference))


def account(plan, expected, study, roles, bank, df, lexical, reference, guard,
            *, summary, seal, mapping):
    """No raw labels, outcomes or role vectors leave this preflight."""
    guard()
    reader._inputs(plan, expected, study, roles, bank)
    saved = bound(reference, summary, seal, mapping)
    rows = len(reference.slot)
    require(plan.order == reference.order and lexical.post.shape[0] == rows
            and df.shape == (ATOMS,) and df.dtype.kind in 'iu'
            and df.min() >= 0 and df.max() <= rows
            and sha(df.astype('<i8')) == plan.semantic_df, 'Corpus alignment')
    sizes = tuple(len(x.topics) for x in roles)
    report = geometry(rows, len(reference.first), sizes)
    groups = {}
    for x in roles:
        n = len(x.topics)
        require(x.teacher.vectors.shape == (n, WIDTH)
                and x.student.keys.shape == x.student.weights.shape == (n, 64)
                and x.student.vectors.shape == (n, 2, 64, 128), 'Reader width')
        sem = lex = 0
        for i in range(n):
            if i % 128 == 0:
                guard()
            s, b = reader.visits(df, lexical, x.student, i)
            sem += s
            lex += b
        groups[x.role] = postings(sem, lex)
    guard()
    return dict(**report, alias_score_bytes=saved * report['questions'] * 8, roles=groups)
