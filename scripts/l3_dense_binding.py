"""Private FIT identity bridge. Pure projection, not a mixed-file runner."""

from hashlib import sha256
from io import BytesIO
import json
from typing import NamedTuple

import numpy as np

from l3_dense_inventory import WIDTH, identity
from l3_dense_readout import calibration, check_vectors
from l3_isolation import order_sha
from l3_supply import require
from l3_train_reader import restore
from l3_visibility import payload, raw_inputs, witness


FIT = 256


class Frame(NamedTuple):
    topics: tuple
    positions: tuple  # sorted, not the writer's grade-dependent order
    displays: tuple


class Binding(NamedTuple):
    topics: tuple
    positions: np.ndarray  # private, display order
    slots: np.ndarray
    lexical: np.ndarray


def unsigned(raw, limit):
    require(0 < len(raw) <= 10 and raw.isdigit(), 'Expected ordinal')
    x = int(raw)
    require(x < limit and raw == str(x).encode(), 'Ordinal range')
    return x


def frame(draw, roles, inputs, topic_count, document_count):
    """Only for the exact compact writer; never decode the mixed structures."""
    require(draw['fit'] == 2048 and sha256(roles).hexdigest() == draw['files']['roles.json']
            and sha256(inputs).hexdigest() == draw['files']['inputs.json'], 'Draw pin')
    head = b'{"endpoints":[[['
    require(roles.startswith(head) and inputs.startswith(b'[[['), 'Compact layout')
    cursor = len(head)
    shown = []
    for _ in range(FIT):
        end = roles.index(b'],[', cursor)
        positions = sorted(unsigned(v, document_count) for v in roles[cursor:end].split(b','))
        require(len(positions) == len(set(positions)) == 5, 'Shown group')
        shown.append(tuple(positions))
        cursor = roles.index(b']],[[', end + 3) + 5
    require(len({p for row in shown for p in row}) == 5 * FIT, 'Shared endpoint')
    field = b'"fit":['
    require(roles.count(field) == 1, 'FIT field')
    cursor = roles.index(field) + len(field)
    topics = []
    for _ in range(FIT):
        end = roles.index(b',', cursor)
        topics.append(unsigned(roles[cursor:end], topic_count))
        cursor = end + 1
    require(len(set(topics)) == FIT, 'Repeated topic')

    start = 0
    for i in range(1, FIT + 1):
        end = inputs.index(b']],[[', start)
        if i in (32, FIT):
            prefix = inputs[:end + 2] + b']'
            require(sha256(prefix).hexdigest() == draw['prefixes'][str(i)]['inputs'],
                    'Input prefix')
        start = end + 5
    decoded = json.loads(prefix)
    require(len(decoded) == FIT, 'FIT length')
    displays = tuple(restore(row, [0, 0], (0, 0)) for row in decoded)
    require(len({v.query for v, _ in displays}) == FIT, 'Duplicate student query')
    return Frame(tuple(topics), tuple(shown), displays)


def texts(draw, topics, qrels, queries):
    require(len(topics) == FIT, 'FIT topics')
    return _ordered_texts(draw, topics, qrels, queries)


def _ordered_texts(draw, topics, qrels, queries):
    """Recover qrel insertion order, without decoding any document or grade."""
    def body(data, name, header):
        require(sha256(data).hexdigest() == draw['sources'][name], 'Source SHA')
        lines = BytesIO(data)
        require(lines.readline().rstrip(b'\r\n') == header, 'Source header')
        return lines

    keys = {}
    for row in body(qrels, 'qrels.train.tsv', b'qid\t-\tpid\trel'):
        qid = row.split(None, 1)[0].decode()
        keys.setdefault(qid, len(keys))
    require(order_sha(keys) == draw['order']['queries'], 'QID order')
    wanted = set(topics)
    require(len(topics) == len(wanted) > 0, 'Query projection')
    result = {}
    for row in body(queries, 'queries.train.tsv', b'qid\ttext'):
        raw, sep, value = row.partition(b'\t')
        key = raw.decode()
        require(sep and key in keys, 'Query identity')
        ordinal = keys.pop(key)
        if ordinal in wanted:
            text = value.decode().strip()
            require(text, 'Empty text')
            result[ordinal] = text
    require(not keys and result.keys() == wanted, 'Missing query')
    return result


def student(tokenizer, selected, role):
    """Run the original tokenizer and witness only on the projected rows."""
    keys = sorted(selected)
    result = {}
    for i in range(0, len(keys), 16):
        ids = keys[i:i + 16]
        batch = [selected[p] for p in ids]
        values = raw_inputs(tokenizer, batch)
        witness(tokenizer, batch, role, values)
        for p, words in zip(ids, values, strict=True):
            require(words, 'Empty student tokens')
            result[p] = payload(words, role)
    return result


def bind(fit, questions, documents, mapping, lexical, terms, *, tokenizer):
    """Keep each lexical row even when a teacher prefix is shared."""
    require(questions.keys() == set(fit.topics)
            and documents.keys() == {p for row in fit.positions for p in row},
            'Projection scope')
    require(mapping.slot.ndim == 1 and mapping.slot.dtype.str == '<i4'
            and len(mapping.slot) == lexical.post.shape[0] and mapping.key.dtype.str == '|V32',
            'Mapping layout')
    q = student(tokenizer, questions, 'query')
    docs = student(tokenizer, documents, 'document')
    observed, lexical_rows = [], []
    for i, positions, display in zip(fit.topics, fit.positions, fit.displays, strict=True):
        view, values = display
        lookup = {docs[p]: p for p in positions}
        require(q[i] == view.query and set(view.documents) == lookup.keys(),
                'Student alignment')
        ids = [lookup[raw] for raw in view.documents]
        for p in ids:
            require(0 <= mapping.slot[p] < len(mapping.key)
                    and mapping.key[mapping.slot[p]].tobytes() == identity(documents[p][:WIDTH]),
                    'Dense prefix')
        raw = lexical.score(terms(questions[i]), 1., positions=ids).scores
        require(np.array_equal(raw, values), 'Lexical mismatch')
        observed.append(ids)
        lexical_rows.append(raw)
    pos = np.asarray(observed, dtype='<i4')
    return Binding(fit.topics, pos, mapping.slot[pos], np.stack(lexical_rows))


def measure(binding, topics, queries, query_pin, slots, docs, document_pin):
    """Consume only the sorted unique projected slots and the 256 FIT queries."""
    require(tuple(topics) == binding.topics and binding.slots.shape == (FIT, 5)
            and np.array_equal(slots, np.unique(binding.slots)), 'Teacher order')
    require(slots.dtype.kind in 'iu' and slots.min() >= 0 and queries.ndim == 2
            and queries.shape[1] > 0, 'Teacher inputs')
    dim = queries.shape[1]
    check_vectors(queries, (FIT, dim), query_pin)
    check_vectors(docs, (len(slots), dim), document_pin)
    aligned = docs[np.searchsorted(slots, binding.slots)]
    d = np.einsum('ij,ikj->ik', queries, aligned, dtype=np.float64, optimize=False)
    return calibration(d, binding.lexical)
