"""One private TRAIN text projection after independent FIT approval.

Only the custodian takes a filesystem root. The supervisor supplies the
authenticated reference, terminal pins, both locks and the resource guard.
Do not publish the message or scope; neither is a job acceptance receipt.
"""

import json
import os

from l3_lex_verify import raw
from l3_query_capture import Scope, development_grant
from l3_query_frame import Panel, message, origin_pin, single
from l3_query_grading import parents
from l3_supply import require
from l3_supply_run import sha
from l3_t2_supply import FILES, validate
from l3_train_projection import DRAW, parent
from l3_train_terminal import CENSUS, IDENTITY, LEXICAL


def _draw(root):
    results = root / 'results'
    draw = parent(root, 'ta3103', DRAW)
    census = results / 'f3001'
    require(not os.path.lexists(census / 'failure.json')
            and not os.path.lexists(root / 'logs/f3001.stop')
            and json.loads(raw(census / 'done.json')) == dict(sha256=CENSUS), 'Census')
    original, _ = parents(raw(results / 'ta3103/receipt.json'), raw(census / 'receipt.json'))
    require(original == draw and draw['parents']['tf'] == LEXICAL
            and draw['sources']['collection.tsv'] == IDENTITY['corpus']
            and draw['order']['documents'] == IDENTITY['order'], 'Draw lineage')
    return draw


def issue(root, role, document, calibration, frozen, guard):
    """Derive the scope without relying on an encoder's self-declared input."""
    guard()
    fit = development_grant(role, document, calibration, frozen)
    require(fit['order'] == IDENTITY['order'], 'Reference order')
    draw = _draw(root)
    require(fit['origin'] == origin_pin(draw), 'FIT draw')
    guard()
    roles = raw(root / 'results/ta3103/roles.json')
    require(sha(roles) == draw['files']['roles.json'], 'Role pin')

    def source(name):
        guard()
        size, oid = FILES[name]
        data = raw(root / 'cache/t2' / oid)
        require(validate(data, size, oid) == draw['sources'][name], 'TRAIN input')
        return data

    panel = single(draw, role, roles, source('qrels.train.tsv'), source('queries.train.tsv'))
    scope = Scope(role, panel.pin, document, calibration)
    scope.bind(panel, fit)
    guard()
    return scope, message(*panel[:-1])


def read(scope, frozen, receive):
    """Accept the one canonical message using an independently provided scope."""
    require(scope.role in ('depth', 'general'), 'Development only')
    fit = scope.authorize(frozen)
    require(fit['order'] == IDENTITY['order'], 'Reference order')
    data = receive()
    require(type(data) is bytes and sha(data) == scope.source, 'Panel bytes')
    version, origin, role, topics, questions = json.loads(data)
    require(version == 'L3.4f' and role == scope.role and origin == fit['origin']
            and type(topics) is list and type(questions) is list, 'Panel envelope')
    panel = Panel(role, tuple(topics), tuple(questions), origin, scope.source)
    scope.bind(panel, fit)
    return panel
