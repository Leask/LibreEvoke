"""L3.5d document-only reference. Caller owns locks and authenticates terminals."""

from io import BytesIO
import json
import math
import re
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

import l3_dense_admit as admit
from l3_dense_batches import measure, windows
from l3_dense_inventory import BLOCK, Slots, Source, read_window, restore, samples
from l3_dense_pilot import put, read, read_one, schedule, sync_dir
from l3_dense_readout import Corpus, check_vectors
from l3_dense_teacher import verify_probe
from l3_supply import require
from l3_supply_run import encode, save, sha
from l3_train_guard import digest


POLICY = 'document/stable-characters/4/fp32/v1'


class Reference(NamedTuple):
    source: Path
    spec: Source
    plan: Slots
    mapping: dict
    pilot: Path
    marks: tuple
    teacher: dict
    anchor: str


class Segment(NamedTuple):
    """Only construct from a separately accepted worker receipt and exit."""
    folder: Path
    record: dict
    pin: str


def teacher_key(meta):
    verify_probe(meta['probe'])
    require(meta['role'] == 'document' and meta['batch'] == 4 and meta['tf32'] is False
            and re.fullmatch('[a-f0-9]{64}', meta['warmup']), 'Teacher reference')
    return sha(encode({k: v for k, v in meta.items() if k != 'probe'}))


def observe(root, run, proc):
    """The external launcher waits for the supervisor, never just its worker."""
    if not re.fullmatch('ti35[0-9]{2}', run):
        admit.limits(run)
    code = proc.wait()
    logs = root / 'logs'
    status = logs / (run + '.exit.json')
    pin = digest(status) if status.is_file() else None
    evidence = dict(run=run, supervisor=proc.pid, returncode=code, exit_sha256=pin)
    mark = save(logs / (run + '.wait.json'), evidence)
    sync_dir(logs)
    require(code == 0 and pin is not None, 'Supervisor did not finish')
    return mark


def outer_exit(root, package, job, pin):
    """Evidence must come from the launcher after wait(), not the worker log."""
    run, receipt, exit_pin = job
    doc = admit.terminal(root, run, package, receipt, exit_pin)
    data = read(root / 'logs' / (run + '.wait.json'))
    wanted = dict(run=run, exit_sha256=exit_pin, supervisor=doc['supervisor'], returncode=0)
    require(sha(data) == pin and data == encode(wanted) + b'\n', 'Supervisor exit witness')
    return doc


def resources(doc, folder, starts):
    """Check nested intervals and CUDA peak, even on an early token veto."""
    info = doc['result']
    screen = info['pilot']
    probe = info['teacher']['probe']
    require(0 < probe['peak_mib'] * 2 ** 20 <= doc['peak_cuda'], 'CUDA accounting')
    costs = []
    for start, mark in zip(starts, screen['manifests'], strict=True):
        data = read(folder / f'document-{start:07d}.json')
        require(sha(data) == mark, 'Pilot interval')
        row = json.loads(data)['row']
        costs.extend(arm['seconds'] for arm in (row['chars'], row['tokens']) if arm)
    wall = screen.get('wall_seconds', 0.)
    require(0 < math.fsum(costs) <= wall and wall + probe['seconds'] <= doc['elapsed'],
            'Pilot time accounting')


def open_reference(root, package, inventory, pilot, exits):
    """No paths inferred by scanning; all identity pins come from outside."""
    require(len(exits) == 2, 'Completion witnesses')
    first = outer_exit(root, package, inventory, exits[0])['result']
    doc = outer_exit(root, package, pilot, exits[1])
    second = doc['result']
    rest = admit.accept(root, package, inventory, pilot)
    a, b = inventory[0], pilot[0]
    resources(doc, root / 'results' / b / 'vectors', first['starts'])
    spec = Source(**first['source'])
    source = root / 'cache/t2' / spec.digest
    path = root / 'results' / a / 'mapping.npz'
    require(digest(path) == first['file'] and source.resolve() == source, 'Mapping drift')
    plan = restore(path, spec, first['mapping'])
    require(rest == schedule(spec.unique, samples(spec.unique)), 'Covered slots')
    marks = second['pilot']['manifests']
    anchor = sha(encode(dict(policy=POLICY, package=package, inventory=inventory, pilot=pilot,
                             mapping=first['mapping'], reference=marks, exits=exits,
                             teacher=teacher_key(second['teacher']))))
    return Reference(source, spec, plan, first['mapping'], root / 'results' / b / 'vectors',
                     tuple(marks), second['teacher'], anchor)


def extension_block(folder, step, marker, texts):
    """Verify character lengths, stable permutation and input, not just slot count."""
    a, b = step
    path = folder / f'document-{a:07d}.npy'
    data = read(path.with_suffix('.json'))
    require(sha(data) == marker, 'Continuation sidecar')
    meta = json.loads(data)
    row = meta['row']
    sizes = list(map(len, texts))
    order = sorted(range(len(texts)), key=sizes.__getitem__)
    require(b - a == len(texts) and meta['lengths'] == sizes
            and row['policy'] == POLICY and row['start'] == a and row['count'] == b - a
            and row['input'] == sha(encode(texts))
            and row['sort'] == sha(np.asarray(order, dtype='<i4'))
            and 0 < row['seconds'] < math.inf, 'Continuation identity')
    raw = read(path)
    require(sha(raw) == meta['vector'], 'Continuation checksum')
    stream = BytesIO(raw)
    matrix = np.load(stream, allow_pickle=False)
    require(stream.tell() == len(raw), 'Trailing bytes')
    check_vectors(matrix, (b - a, 4096), row['output'])
    return matrix


def exact_files(folder, starts):
    names = {f'document-{a:07d}.{ext}' for a in starts for ext in ('npy', 'json')}
    require(folder.is_dir() and folder.resolve() == folder
            and {f.name for f in folder.iterdir()} == names, 'Window set')


def layout(ref, segments):
    """Ordinals count only missing windows; no hole or overlap is admissible."""
    starts = samples(ref.spec.unique)
    rest = schedule(ref.spec.unique, starts)
    exact_files(ref.pilot, starts)
    owners = {a: (ref.pilot, pin) for a, pin in zip(starts, ref.marks, strict=True)}
    previous, at = ref.anchor, 0
    for segment in segments:
        r = segment.record
        require(sha(encode(r)) == segment.pin and r['parent'] == previous
                and r['anchor'] == ref.anchor and r['policy'] == POLICY,
                'Continuation chain')
        end = r['end']
        require(type(end) is int and r['begin'] == at < end <= len(rest)
                and r['ranges'] == [list(w) for w in rest[at:end]]
                and r['rows'] == sum(b - a for a, b in rest[at:end])
                and len(r['marks']) == end - at, 'Continuation range')
        exact_files(segment.folder, [a for a, _ in rest[at:end]])
        for (start, _), mark in zip(rest[at:end], r['marks'], strict=True):
            owners[start] = (segment.folder, mark)
        previous, at = segment.pin, end
    return rest, at, previous, owners


def extend(ref, segments, request, folder, teacher, meta, guard, *, intervals=None):
    """Fresh directory, reviewed parents only. A partial folder is never an input."""
    guard()
    require(teacher_key(meta) == teacher_key(ref.teacher), 'Teacher drift')
    rest, begin, parent, _ = layout(ref, segments)
    predecessor, start, end = request
    require(predecessor == parent and type(start) is int and start == begin,
            'Unexpected continuation point')
    require(type(end) is int and begin < end <= len(rest), 'Empty or oversized segment')
    require(folder.resolve() == folder, 'Output path')
    folder.mkdir()
    marks, count = [], 0
    with ref.source.open('rb') as stream:
        for a, b in rest[begin:end]:
            guard()
            before = time.monotonic()
            texts = read_window(stream, ref.plan, a, b)
            matrix, sizes, order, seconds = measure(texts, teacher.encode, teacher.sync)
            guard()
            row = dict(start=a, count=b - a, policy=POLICY, seconds=seconds,
                       input=sha(encode(texts)), sort=sha(order.astype('<i4')),
                       output=sha(matrix))
            mark = put(folder, a, matrix, row, sizes.tolist())
            saved = extension_block(folder, (a, b), mark, texts)
            require(saved.tobytes() == matrix.tobytes(), 'Continuation readback')
            marks.append(mark)
            count += b - a
            if intervals is not None:
                intervals.append(time.monotonic() - before)
    exact_files(folder, [a for a, _ in rest[begin:end]])
    guard()
    return dict(anchor=ref.anchor, policy=POLICY, parent=parent, begin=begin, end=end,
                ranges=[list(w) for w in rest[begin:end]], marks=marks, rows=count)


def blocks(ref, segments, guard):
    """Recover the three leading pieces in RAM only, then stream in slot order."""
    rest, at, _, owners = layout(ref, segments)
    require(at == len(rest), 'Incomplete coverage')
    prefix = np.empty((BLOCK, 4096), dtype='<f4')
    with ref.source.open('rb') as stream:
        for a, b in windows(ref.spec.unique):
            guard()
            folder, pin = owners[a]
            texts = read_window(stream, ref.plan, a, b)
            if folder == ref.pilot:
                x, _ = read_one(folder, a, pin, texts)
            else:
                x = extension_block(folder, (a, b), pin, texts)
            if a < BLOCK:
                prefix[a:b] = x
                if b == BLOCK:
                    yield 0, prefix
            else:
                yield a, x
    guard()
    require(layout(ref, segments)[3] == owners, 'Stream drift')


def seal(ref, segments, guard):
    """Caller keeps this summary in an independently pinned terminal receipt."""
    hashes = [sha(x) for _, x in blocks(ref, segments, guard)]
    n = ref.spec.unique
    require(len(hashes) == (n + BLOCK - 1) // BLOCK, 'Block count')
    return dict(anchor=ref.anchor, tail=segments[-1].pin, order=ref.spec.order,
                slots=n, rows=ref.spec.rows, vectors=hashes)


def reader(ref, segments, summary, pin, guard):
    """Caller must consume to EOF. tiles() also checks every logical hash."""
    require(sha(encode(summary)) == pin and summary['anchor'] == ref.anchor
            and summary['order'] == ref.spec.order and summary['slots'] == ref.spec.unique
            and summary['rows'] == ref.spec.rows and segments
            and summary['tail'] == segments[-1].pin, 'Stream seal')
    corpus = Corpus(ref.spec.order, ref.plan.slot, ref.plan.first, ref.mapping,
                    tuple(summary['vectors']))
    return corpus, blocks(ref, segments, guard)
