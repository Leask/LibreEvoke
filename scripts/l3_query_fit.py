"""FIT-only bridge for the original L3.4j coefficient. No job entry point.

The custodian holds the producer locks and an independently checked Reference.
Only pass (scope, questions) to WeMM, and (request, request.digest()) to the
full document seal. Never send a Projection or the grid to scoring.
"""

import json
from typing import NamedTuple

import l3_query_capture as teacher
import l3_query_coefficient as fit
import l3_query_corpus as sparse
import l3_query_source as source
from l3_lex_verify import raw
from l3_query_frame import Panel, message
from l3_query_frozen import encoder_key
from l3_query_slots import Request
from l3_query_student import Packet, lexical
from l3_query_vectors import pin
from l3_supply import require
from l3_supply_run import ROOT, encode, sha
from l3_t2_supply import FILES, validate
from l3_visibility_pilot import tokenizer
from l3_wemm_stream import teacher_key


class Projection(NamedTuple):
    scope: teacher.Scope
    questions: bytes
    grid: fit.Grid
    request: Request

    def digest(self, proof):
        return sha(encode(['L3.4s', proof, self.scope, sha(self.questions),
                           self.grid.digest(), self.request.digest()]))


def reference(ref):
    """Pin the independently reopened document inventory, not an arbitrary path."""
    return sha(encode(['L3.4s-reference', ref.anchor, ref.spec, ref.mapping,
                       teacher_key(ref.teacher)]))


def issue(root, proof, ref, approved_reference, guard):
    """Source custodian. Reconstruct just the authorized FIT prefix and its grid."""
    guard()
    require(root == ROOT and reference(ref) == approved_reference
            and ref.source == root / 'cache/t2' / ref.spec.digest, 'Document reference')
    audit = sparse.accepted(root, proof)
    require(audit['order'] == ref.spec.order and audit['scored'] is False
            and audit['lexical_pin'] == fit.LEXICAL, 'Sparse parent')
    draw = source._draw(root)
    guard()
    tok, versions = tokenizer()
    require(draw['versions'] == versions, 'FIT runtime')
    probe = lexical(root)
    full = dict(corpus=ref.spec.digest, docs=ref.spec.rows, order=ref.spec.order)
    index = sparse._lexical(root / 'results/tf3001', full, guard)

    def load(run, name):
        guard()
        if run == 'source':
            size, oid = FILES[name]
            value = raw(root / 'cache/t2' / oid)
            require(validate(value, size, oid) == draw['sources'][name], 'FIT source')
            return value
        permitted = {'ta3103': ('receipt.json', 'roles.json', 'inputs.json'),
                     'f3001': ('receipt.json',)}
        require(name in permitted[run], 'Unexposed input')
        return raw(root / 'results' / run / name)

    panel, grid, request = fit.project(load, ref, index, tok, probe, guard)
    scope = teacher.Scope('fit', panel.pin, teacher_key(ref.teacher), None)
    scope.bind(panel, scope.authorize(None))
    require(source._draw(root) == draw and sparse.accepted(root, proof) == audit
            and reference(ref) == approved_reference, 'FIT parent drift')
    guard()
    return Projection(scope, message(*panel[:-1]), grid, request)


def read(scope, receive):
    """Question-only worker. Authenticate before decoding even the first ordinal."""
    require(scope.role == 'fit', 'FIT only')
    scope.authorize(None)
    raw_panel = receive()
    require(type(raw_panel) is bytes and sha(raw_panel) == scope.source, 'FIT message')
    version, origin, role, topics, questions = json.loads(raw_panel)
    require(version == 'L3.4f' and role == 'fit'
            and type(topics) is list and type(questions) is list, 'FIT envelope')
    panel = Panel(role, tuple(topics), tuple(questions), origin, scope.source)
    scope.bind(panel, None)
    return panel


class Approval(NamedTuple):
    """Supplied out of band, after the respective terminal and custody checks."""

    parents: str
    reference: str
    projection: str
    seal: str
    subset: str
    capture: str

    def digest(self):
        require(all(type(p) is str and len(p) == 64 and len(bytes.fromhex(p)) == 32
                    for p in self), 'Prior approvals')
        return sha(encode(['L3.4s-approval', self]))


def inputs(approval, expected, proof, ref, private, packet: Packet, docs, guard):
    """CPU only. Feed receipt(*args) and in a different process verify(raw, *args)."""
    guard()
    require(approval.digest() == expected and reference(ref) == approval.reference
            and private.digest(proof) == approval.projection
            and packet.expected == approval.capture, 'FIT authorization')
    scope, questions, grid, request = private
    panel = read(scope, lambda: questions)
    require(panel.origin == grid.origin and panel.pin == grid.source
            and panel.topics == grid.binding.topics and request == grid.selection(ref)
            and scope.document == teacher_key(ref.teacher), 'FIT join')
    vectors, meta = teacher.verify(scope, panel, *packet, guard)
    pins = fit.Pins(expected, grid.digest(), request.digest(), approval.seal,
                    approval.subset, pin(vectors), encoder_key(meta))
    guard()
    return pins, pins.digest(), ref, grid, vectors, meta, docs, guard
