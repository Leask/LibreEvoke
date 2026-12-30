"""Durable, one-shot transport for L3.4 query features, not a job launcher.

The custodian supplies a fixed study root, both locks, a reviewed job, external
terminal hashes and a live resource/stop guard. The worker never issues its own
exit evidence. A restored Packet still needs the original FIT or TRAIN verifier.
"""

import json
import os
import re
import stat
from typing import NamedTuple

import l3_query_capture as teacher
import l3_query_fit as fit
import l3_query_source as source
import l3_query_student as student
from l3_query_frame import SIZES
from l3_stage_wait import waited
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_terminal import IDENTITY


CLAIM = 'claim.json'
BODY = 'values.bin'
RECORD = 'encoder.json'
MAX_RECORD = 65536


class Job(NamedTuple):
    run: str
    package: str
    encoder: str
    scope: teacher.Scope

    def authorize(self, frozen):
        require(type(self.scope) is teacher.Scope
                and re.fullmatch('tq34[0-9]{2}', self.run)
                and re.fullmatch('[a-f0-9]{64}', self.package)
                and self.encoder in ('teacher', 'student'), 'Query job')
        approved = self.scope.authorize(frozen)
        if approved is None:
            require(self.encoder == 'teacher', 'Reuse FIT student')
        else:
            require(approved['order'] == IDENTITY['order'], 'Document order')

    def claim(self):
        return encode(['L3.4u', self]) + b'\n'

    def folder(self, root):
        # Never key a retry by run, approval, package, time or output digest.
        parent = root / 'results'
        require(parent.resolve() == parent and parent.is_dir(), 'Study root')
        return parent / f'query-{self.scope.role}-{self.encoder}'

    def size(self):
        n = SIZES[self.scope.role]
        return (n + 2) * 4096 * 4 if self.encoder == 'teacher' else n * student.ROW


class Pins(NamedTuple):
    receipt: str
    exit: str
    wait: str


def _sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        require(f.write(data) == len(data), 'Short write')
        f.flush()
        os.fsync(fd)
    _sync(path.parent)


def _private(info):
    return info.st_uid == os.geteuid() and not info.st_mode & 0o077


def _read(path, limit, exact=True):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and _private(info) and info.st_nlink == 1
            and (info.st_size == limit if exact else 0 < info.st_size <= limit),
            'Private packet file')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        require(os.path.samestat(info, os.fstat(fd)), 'Packet identity')
        data = f.read(info.st_size)
        require(len(data) == info.st_size and not f.read(1), 'Short or trailing data')
    return data


def _inventory(folder, names):
    info = folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and _private(info)
            and {p.name for p in folder.iterdir()} == set(names), 'Private packet inventory')


def _header(job, record):
    require(type(record) is bytes and 0 < len(record) <= MAX_RECORD, 'Record size')
    row = json.loads(record)
    dense = job.encoder == 'teacher'
    require(encode(row) + b'\n' == record and tuple(row['scope']) == job.scope
            and row['version'] == (teacher.VERSION if dense else student.VERSION),
            'Packet header')
    return row['body' if dense else 'payload']


def capture(root, job, frozen, receive, guard, *, model=None):
    """One invocation per exclusive writer. Never remove a failed claim."""
    guard()
    job.authorize(frozen)
    require((model is not None) == (job.encoder == 'teacher'), 'Model role')
    folder = job.folder(root)
    folder.mkdir(mode=0o700)
    _sync(folder.parent)
    _inventory(folder, ())
    _write(folder / CLAIM, job.claim())
    guard()

    def read():
        if job.scope.role == 'fit':
            return fit.read(job.scope, receive)
        return source.read(job.scope, frozen, receive)

    if job.encoder == 'teacher':
        record, body = teacher.capture(job.scope, read, model, guard, frozen=frozen)
    else:
        record, body = student.capture(root, job.scope, frozen, read, guard)
    require(type(body) is bytes and len(body) == job.size()
            and sha(body) == _header(job, record), 'Packet body')
    guard()
    _write(folder / BODY, body)
    guard()
    _write(folder / RECORD, record)
    _inventory(folder, (CLAIM, BODY, RECORD))
    guard()
    return sha(record)


def recover(root, job, frozen, pins, guard):
    """Return bytes, not accepted features. No source, model or grading calls."""
    guard()
    job.authorize(frozen)
    require(type(pins) is Pins and all(re.fullmatch('[a-f0-9]{64}', p) for p in pins),
            'External pins')
    end = waited(root, job.run, pins.exit, pins.wait)
    require(type(end['code']) is int and type(end['supervisor']) is int
            and end['supervisor'] > 0 and end['package'] == job.package
            and end['claim'] == sha(job.claim()) and end['receipt'] == pins.receipt,
            'Terminal lineage')
    folder = job.folder(root)
    _inventory(folder, (CLAIM, BODY, RECORD))
    guard()
    require(_read(folder / CLAIM, len(job.claim())) == job.claim(), 'Packet owner')
    record = _read(folder / RECORD, MAX_RECORD, exact=False)
    require(sha(record) == pins.receipt, 'Receipt changed')
    digest = _header(job, record)
    guard()
    body = _read(folder / BODY, job.size())
    require(sha(body) == digest, 'Packet changed')
    guard()
    return student.Packet(record, body, pins.receipt)
