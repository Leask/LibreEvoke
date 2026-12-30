"""Private TRAIN preparation only. No real-data entry point or sampler.

Use already authenticated parents and fixed, independently prepared
plans. Pass only the returned arm to a separate learner, not this module,
the plans, the index or their provenance.
"""

from collections import Counter, defaultdict
from typing import NamedTuple

from l3_blind_inputs import View, bits, present
from l3_contexts import components
from l3_lex_score import Lexical
from l3_supply import require
from l3_visibility import CONTENT, ROLES


class Plan(NamedTuple):
    topic: str
    shown: tuple[int, int, int, int, int]
    diagnostic: tuple[int, int]
    flips: tuple[bool, bool, bool]


class Question(NamedTuple):
    student: bytes
    lexical: tuple[str, ...]


class Example(NamedTuple):
    view: View
    offsets: tuple[float, float, float, float, float]


def _payload(data, role):
    require(type(data) is bytes and len(data) % 4 == 0
            and 4 <= len(data) // 4 <= CONTENT + 3
            and data[:8] == b'\x02\0\0\0' + ROLES[role].to_bytes(4, 'little')
            and data[-4:] == b'\x01\0\0\0', 'Student payload')


def _families(roots, n, selected, edges, tokens):
    """All members of each selected singleton, including unjudged bridges."""
    size = len(roots) - n
    require(all(type(i) is int and 0 <= i < size for i in tokens),
            'Document ordinal')
    members = {i for i in range(size) if roots[n + i] in selected}
    require(members == tokens.keys(), 'Incomplete or extra document payloads')
    links = set()
    for i, j in edges:
        require(type(i) is int and type(j) is int and 0 <= j < i < size
                and roots[n + i] == roots[n + j], 'Passage edge')
        if i in members:
            links.add((i, j))
    first = {}
    for i in sorted(members):
        _payload(tokens[i], 'document')
        j = first.setdefault(tokens[i], i)
        if j != i:
            require(roots[n + i] == roots[n + j], 'Student crossing')
            links.add((i, j))
    return components(size, links)


def _disclose(plan, row, families, tokens, query, reveal):
    require(type(query) is Question and type(query.lexical) is tuple
            and all(type(t) is str and t and '\0' not in t for t in query.lexical),
            'Query inputs')
    _payload(query.student, 'query')
    require(type(plan.shown) is tuple and len(plan.shown) == 5
            and type(plan.diagnostic) is tuple and len(plan.diagnostic) == 2,
            'Slate shape')
    ids = plan.shown + plan.diagnostic
    require(all(type(i) is int and i in row for i in ids), 'Explicit judgment')
    grades = defaultdict(set)
    for i, grade in row.items():
        grades[families.get(i, i)].add(grade)
    chosen = {families.get(i, i) for i in ids}
    require(len(chosen) == 7 and all(len(grades[k]) == 1 for k in chosen),
            'Repeated or mixed family')
    require(row[ids[4]] == 0 and all({row[ids[i]], row[ids[i + 1]]} == {2, 3}
                                    for i in (0, 2, 5)), 'Endpoint grades')

    signs = tuple(row[ids[i]] - row[ids[i + 1]] for i in (0, 2))
    docs = tuple(tokens[i] for i in plan.shown)
    view = present(query.student, docs, signs, plan.flips, reveal)
    # A token-equivalent sibling can have a different lexical tail.
    binding = dict(zip(docs, plan.shown, strict=True))
    return view, query, binding


def compile_arm(plans, reveal, *, table, positions, roots, edges, tokens,
                questions, index, scale):
    """Check one whole arm before lookup; fail closed without replacement.

    table: all TRAIN judgments in f3001 order. positions: all PIDs in
    tf3001 order, mapped to zero-based ordinals. roots: f3001 including
    background. edges: the union of the three i3002 passage edge sets.
    This checks consistency, not the upstream receipts or hidden RNG.
    """
    bits(reveal, 2)
    require(type(plans) is tuple and plans
            and all(type(p) is Plan and type(p.topic) is str for p in plans),
            'Fixed plans')
    wanted = {p.topic for p in plans}
    require(len(plans) == len(wanted) and wanted == questions.keys(),
            'Topic coverage')
    n, size = len(table), len(positions)
    require(type(index) is Lexical and index.post.shape[0] == size
            and len(roots) == n + size, 'Corpus shape')
    require(all(type(v) is int and v == i for i, v in enumerate(positions.values())),
            'PID order')
    require(all(type(r) is int and 0 <= r <= i and roots[r] == r
                for i, r in enumerate(roots)), 'Outer roots')
    population = Counter(roots[:n])
    selected, rows = set(), {}
    for q, (topic, judgments) in enumerate(table.items()):
        root = roots[q]
        keep = topic in wanted
        if keep:
            require(population[root] == 1, 'Not a singleton')
            selected.add(root)
            rows[topic] = {}
        for pid, grade in judgments.items():
            i = positions.get(pid)
            require(i is not None and roots[n + i] == root
                    and type(grade) is int and 0 <= grade <= 3, 'Judgment binding')
            if keep:
                rows[topic][i] = grade
    require(rows.keys() == wanted, 'Missing topic')
    families = _families(roots, n, selected, edges, tokens)
    prepared = [_disclose(p, rows[p.topic], families, tokens, questions[p.topic], reveal)
                for p in plans]
    require(len({v.query for v, _, _ in prepared}) == len(plans), 'Repeated query')

    # Content order, not qrel/plan order. Only five fixed ordinals per
    # query; the lexical path never needs an observed direction.
    out = []
    for view, query, mapping in sorted(prepared, key=lambda item: item[0].query):
        blind = View(view.query, view.documents, (0, 0))
        offsets = index.offsets(blind, query.student, query.lexical, mapping, scale)
        out.append(Example(view, tuple(map(float, offsets))))
    return tuple(out)
