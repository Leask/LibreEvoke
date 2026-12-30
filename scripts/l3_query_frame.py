"""Private T2 TRAIN query projection; no implicit file or model discovery."""

import json
from typing import NamedTuple

from l3_dense_binding import FIT, _ordered_texts, texts
from l3_supply import require
from l3_supply_run import encode, sha


SIZES = {'fit': FIT, 'depth': 1249, 'general': 2048}
TOTAL = 258042


class Panel(NamedTuple):
    role: str
    topics: tuple
    questions: tuple
    origin: str
    pin: str


def message(role, topics, questions, origin):
    require(role in SIZES and len(questions) == len(topics) == SIZES[role]
            and len(set(topics)) == len(topics)
            and all(type(i) is int and 0 <= i < TOTAL for i in topics), 'Query identity')
    require(all(type(q) is str and q and q == q.strip() and '\0' not in q
                for q in questions), 'Query text')
    return encode(['L3.4f', origin, role, topics, questions])


def fingerprint(role, topics, questions, origin):
    return sha(message(role, topics, questions, origin))


def check(panel):
    require(fingerprint(*panel[:-1]) == panel.pin, 'Query binding')


def origin_pin(draw):
    return sha(encode([draw['files']['roles.json'], draw['roles'],
                       draw['order']['queries'], draw['sources']]))


def _panel(draw, role, topics, table):
    questions = tuple(table[i] for i in topics)
    origin = origin_pin(draw)
    return Panel(role, topics, questions, origin, fingerprint(role, topics, questions, origin))


def calibration_panel(draw, fit, qrels, queries):
    """Only accepts the earlier custodian's already projected FIT frame."""
    table = texts(draw, fit.topics, qrels, queries)
    return _panel(draw, 'fit', fit.topics, table)


def _assignments(draw, roles):
    """Verify the whole split while leaving each array encoded."""
    require(sha(roles) == draw['files']['roles.json'] and roles.startswith(b'{"endpoints":[')
            and roles.endswith(b'}}\n') and roles.count(b',"split":{') == 1, 'Role envelope')
    raw = roles.rsplit(b',"split":{', 1)[1][:-3]
    require(raw.startswith(b'"depth":['), 'Split layout')
    depth, tail = raw[len(b'"depth":'):].split(b',"fit":')
    fit, tail = tail.split(b',"general":')
    general, reserved = tail.split(b',"reserved":')
    # JSON packs the split dict alphabetically, but hashes the original NamedTuple.
    ordered = b'[' + b','.join((fit, depth, general, reserved)) + b']'
    require(sha(ordered) == draw['roles'] and draw['fit'] == 2048, 'Split digest')
    return {'depth': depth, 'general': general}


def _topics(draw, role, data):
    rows = json.loads(data)
    require(type(rows) is list and len(rows) == draw[role] == SIZES[role]
            and all(type(i) is int and 0 <= i < TOTAL for i in rows), 'Role dimensions')
    return tuple(rows)


def single(draw, role, roles, qrels, queries):
    """One authorized development role; never interpret the other split arrays."""
    require(role in ('depth', 'general'), 'Development only')
    topics = _topics(draw, role, _assignments(draw, roles)[role])
    table = _ordered_texts(draw, topics, qrels, queries)
    return _panel(draw, role, topics, table)


def development(draw, roles, qrels, queries):
    """Post-calibration custodian only. Caller verifies draw and calibration terminals."""
    ids = [_topics(draw, role, data) for role, data in _assignments(draw, roles).items()]
    selected = ids[0] + ids[1]
    require(len(set(selected)) == len(selected), 'Duplicate development topic')
    table = _ordered_texts(draw, selected, qrels, queries)
    return _panel(draw, 'depth', ids[0], table), _panel(draw, 'general', ids[1], table)
