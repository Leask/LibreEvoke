"""Private TRAIN grade projection for a separately admitted scoring process.

No path discovery, text loading into a model, or feedback to fitting. The
caller authenticates successful terminals, calibration and encoder receipts.
"""

from hashlib import sha256
from io import BytesIO
import json
from typing import NamedTuple

import numpy as np

from l3_dense_readout import Judgments
from l3_query_frame import TOTAL as QUESTIONS
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_audit import PINS
from l3_train_corpus import TOTAL as DOCUMENTS
from l3_train_terminal import CENSUS


COUNT = 1613421
ROLES = ('fit', 'depth', 'general', 'reserved')


class Group(NamedTuple):
    role: str
    origin: str
    order: str
    topics: tuple
    roots: tuple
    rows: tuple

    def truth(self, role, origin, topics):
        """Join only to the encoder's separately authenticated role manifest."""
        require((role, origin) == (self.role, self.origin)
                and tuple(topics) == self.topics, 'Encoder identity')
        return Judgments(self.order, np.asarray(self.topics, dtype='<i4'), self.rows)


class Study(NamedTuple):
    fit_roots: tuple
    depth: Group
    general: Group

    def digest(self):
        return sha(encode(['L3.4g', self]))


def parents(assignment, census):
    require(sha(assignment) == PINS['ta3103'] and sha(census) == CENSUS, 'Parent pins')
    record, graph = json.loads(assignment), json.loads(census)
    draw = record['result']
    require(record['run'] == 'ta3103' and graph['run'] == 'f3001'
            and draw['parents']['census'] == CENSUS
            and draw['order'] == graph['order'] and draw['sources'] == graph['input_sha256'],
            'Census lineage')
    return draw, graph


def _layout(draw, graph, roles, data):
    meta = graph['roots']
    total = QUESTIONS + DOCUMENTS
    require(len(data) == meta['size'] == total * 4 and meta['entries'] == total
            and sha(data) == meta['sha256'], 'Root file')
    roots = np.frombuffer(data, dtype='<u4')
    require(np.all(roots <= np.arange(total)) and np.array_equal(roots[roots], roots),
            'Root closure')
    counts = np.bincount(roots[:QUESTIONS], minlength=QUESTIONS)
    require(np.count_nonzero(counts) == graph['groups']['both']['query_groups'], 'Population')
    require(sha(roles) == draw['files']['roles.json'] and roles.startswith(b'{"endpoints":[')
            and roles.endswith(b'}}\n') and roles.count(b',"split":') == 1, 'Role pin')
    # Parse only the split suffix. The private endpoints are never decoded.
    split = json.loads(roles.rpartition(b',"split":')[2][:-2])
    require(set(split) == set(ROLES) and sha(encode([split[k] for k in ROLES])) == draw['roles'],
            'Role order')
    fit, depth, general, reserved = (tuple(split[k]) for k in ROLES)
    selected = fit + depth + general
    require(all(type(i) is int and 0 <= i < QUESTIONS for i in selected + reserved)
            and len(set(selected)) == len(selected)
            and len(fit) == draw['fit'] == 2048 and len(depth) == draw['depth'] == 1249
            and len(general) == draw['general'] == 2048, 'Role dimensions')
    require(np.all(counts[list(fit + depth)] == 1), 'Expected singleton')
    sampled = roots[list(general)]
    groups, sizes = np.unique(sampled, return_counts=True)
    require(len(groups) == draw['general_roots'] == 1814 and sizes.max() == draw['largest'] == 233
            and sizes @ sizes == 56108
            and draw['general_effective'] == len(general) ** 2 / int(sizes @ sizes), 'Geometry')
    require(reserved == tuple(sorted(set(depth).union(groups)))
            and len(reserved) == draw['reserved_roots']
            and counts[list(reserved)].sum() == draw['reserved_topics'], 'Incomplete reserve')
    return roots, fit, depth, general


def _labels(draw, topics, raw, guard):
    require(sha(raw) == draw['sources']['qrels.train.tsv'], 'Qrel pin')
    source = BytesIO(raw)
    require(source.readline().rstrip(b'\r\n') == b'qid\t-\tpid\trel', 'Qrel header')
    selected = {i: {} for i in topics}
    order = sha256()
    ordinals = {}
    count = 0
    for count, line in enumerate(source, 1):
        if not count % 65536:
            guard()
        key = line.split(None, 1)[0]
        if key not in ordinals:
            require(b'\0' not in key, 'Topic key')
            ordinals[key] = len(ordinals)
            order.update(key + b'\0')
        target = selected.get(ordinals[key])
        if target is not None:
            _, _, pid, grade = line.split()
            require(pid.isdigit() and pid not in target
                    and grade in (b'0', b'1', b'2', b'3'), 'Development judgment')
            target[pid] = int(grade)
    require(len(ordinals) == QUESTIONS and count == COUNT and all(selected.values())
            and order.hexdigest() == draw['order']['queries'], 'Qrel order')
    return selected


def _positions(draw, selected, collection, guard):
    """Stream to EOF. Keep only judged positions, never map via a vector slot."""
    wanted = {p for row in selected.values() for p in row}
    positions = {}
    header = next(collection)
    require(header.rstrip(b'\r\n') == b'pid\ttext', 'Collection header')
    data, order = sha256(header), sha256()
    count = 0
    for count, line in enumerate(collection, 1):
        if not count % 65536:
            guard()
        key, sep, _ = line.partition(b'\t')
        require(sep and key.isdigit(), 'Collection key')
        data.update(line)
        order.update(key + b'\0')
        if key in wanted:
            require(key not in positions, 'Duplicate judged PID')
            positions[key] = count - 1
    require(count == DOCUMENTS and positions.keys() == wanted
            and data.hexdigest() == draw['sources']['collection.tsv']
            and order.hexdigest() == draw['order']['documents'], 'Collection binding')
    return positions


def project(assignment, census, roles, roots_file, qrels, collection, guard):
    """Private output. Call only after all required scoring gates have passed."""
    guard()
    draw, graph = parents(assignment, census)
    roots, fit, depth, general = _layout(draw, graph, roles, roots_file)
    selected = _labels(draw, depth + general, qrels, guard)
    positions = _positions(draw, selected, iter(collection), guard)
    origin = sha(encode([draw['files']['roles.json'], draw['roles'],
                         draw['order']['queries'], draw['sources']]))

    def group(role, topics):
        rows = []
        for i in topics:
            row = sorted((positions[k], grade) for k, grade in selected[i].items())
            ids, grades = zip(*row, strict=True)
            require(all(roots[p + QUESTIONS] == roots[i] for p in ids), 'Outside topic root')
            if role == 'depth':
                require(0 in grades and grades.count(2) >= 3 and grades.count(3) >= 3,
                        'Depth support')
            rows.append((ids, grades))
        labels = tuple(int(roots[i]) for i in topics)
        return Group(role, origin, draw['order']['documents'], topics, labels, tuple(rows))

    study = Study(fit, group('depth', depth), group('general', general))
    guard()
    return study
