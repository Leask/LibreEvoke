"""First reusable character segment. No discovery, retries or follow-on grant."""

import json
import math
import os
import re
import time

from l3_dense_admit import package
from l3_dense_inventory import read_window
from l3_dense_pilot import read, sync_dir
from l3_supply import require
from l3_supply_run import encode, save, sha
from l3_train_guard import GIB, digest
from l3_wemm_cost import ROWS, first_observation, reviewed
from l3_wemm_stream import (
    POLICY, Segment, extend, extension_block, layout, teacher_key,
)


PILOT = '80ab2b1d7198ff6c756bc4dcf772509b20933e252a6c4b4ad524bd2f513506aa'
LIMIT = 7200


def fixed(report):
    """Free space must be rechecked, not frozen as a permanent property."""
    return sha(encode({k: v for k, v in report.items()
                       if k not in ('free_bytes', 'payload_floor_met')}))


def plan(root, run, pin):
    require(re.fullmatch('ti35[0-9]{2}', run), 'First producer')
    raw = read(root / 'logs' / (run + '.plan.json'))
    doc = json.loads(raw)
    require(sha(raw) == pin and raw == encode(doc) + b'\n'
            and set(doc) == {'run', 'package', 'cpu', 'inventory', 'pilot', 'waits', 'review'}
            and doc['run'] == run and type(doc['cpu']) is int and doc['cpu'] >= 0,
            'First plan')
    for key, prefix in (('inventory', 'tg'), ('pilot', 'th')):
        name, receipt, exit_pin = doc[key]
        require(re.fullmatch(prefix + '35[0-9]{2}', name), 'Parent identity')
        for value in (receipt, exit_pin):
            require(re.fullmatch('[0-9a-f]{64}', value), 'Parent pin')
    require(len(doc['waits']) == 2 and all(re.fullmatch('[0-9a-f]{64}', x)
            for x in (*doc['waits'], doc['review'], doc['package'])), 'Plan pins')
    code = root / 'code' / run
    pilot = root / 'code' / doc['pilot'][0]
    require(package(code) == doc['package'] and package(pilot) == PILOT
            and all(digest(code / f.name) == digest(f) for f in pilot.iterdir()),
            'Shared pilot package')
    return doc


def parents(root, doc):
    ref, report = reviewed(root, PILOT, doc['inventory'], doc['pilot'], doc['waits'])
    require(fixed(report) == doc['review'] and report['authorized'] is False
            and report['first_request'] == [ref.anchor, 0, 18]
            and report['work']['first_rows'] == ROWS, 'Pilot review')
    return ref, report


def claim_path(root, ref):
    # Repackaging, a new name, or a new pilot timestamp cannot pay twice.
    key = sha(encode([ref.spec.digest, ref.teacher['revision'], POLICY, ROWS]))
    return root / 'logs' / ('first-' + key + '.claim.json')


def produce(root, out, pin, ref, report, teacher, meta, guard):
    """The worker must already hold both locks and a verified plan."""
    guard()
    require(report['payload_floor_met'] and report['anchor'] == ref.anchor
            and teacher_key(meta) == teacher_key(ref.teacher), 'First prerequisites')
    path = claim_path(root, ref)
    mark = save(path, dict(plan=pin, run=out.name, anchor=ref.anchor))
    sync_dir(path.parent)
    intervals = []
    start = time.monotonic()
    rows = extend(ref, (), report['first_request'], out / 'vectors', teacher, meta, guard,
                  intervals=intervals)
    elapsed = time.monotonic() - start
    return dict(claim=mark, record=rows, segment=sha(encode(rows)), teacher=meta,
                windows_s=intervals, extension_s=elapsed)


def seconds(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, 'Interval')
    return x


def resources(result, status, report):
    data = result['output']
    probe = data['teacher']['probe']
    start, end = seconds(status['start']), seconds(status['end'])
    elapsed = seconds(result['elapsed'])
    load = seconds(result['load_s'])
    require(report['pilot']['end'] <= start <= seconds(result['start']) < end
            and elapsed <= end - result['start'] and end - start < LIMIT
            and seconds(result['cpu_s']) < LIMIT and seconds(probe['seconds']) <= load
            and math.fsum([load, seconds(result['admit_s']),
                           seconds(data['extension_s'])]) <= elapsed, 'Time envelope')
    counters = ('peak_kib', 'peak_cuda', 'reserved', 'free_cuda', 'total_cuda',
                'min_disk', 'min_ram', 'initial_disk', 'initial_ram', 'samples')
    require(all(type(result[k]) is int and result[k] > 0 for k in counters)
            and result['samples'] >= 18 and result['peak_kib'] < 32 * 2 ** 20
            and 8 * GIB <= result['min_ram'] <= result['initial_ram']
            and result['initial_ram'] >= 32 * GIB
            and 16 * GIB <= result['min_disk'] <= result['initial_disk']
            and result['initial_disk'] >= report['work']['free_floor_plus_payload']
            and probe['peak_mib'] * 2 ** 20 <= result['peak_cuda'] <= 22 * GIB
            and result['peak_cuda'] <= result['reserved'] <= result['total_cuda']
            and result['free_cuda'] <= result['total_cuda'], 'Resource envelope')


def terminal(root, doc, pin, witnesses):
    run = doc['run']
    out = root / 'results' / run
    logs = root / 'logs'
    require(not os.path.lexists(logs / (run + '.stop'))
            and {p.name for p in out.iterdir()} ==
            {'lock.json', 'receipt.json', 'done.json', 'vectors'}, 'Output set')
    receipt, exit_pin, wait_pin = witnesses
    raw = read(out / 'receipt.json')
    final = read(logs / (run + '.exit.json'))
    wait = read(logs / (run + '.wait.json'))
    require((sha(raw), sha(final), sha(wait)) == (receipt, exit_pin, wait_pin)
            and read(out / 'done.json') == encode(dict(sha256=receipt)) + b'\n',
            'Independent pins')
    result, status = json.loads(raw), json.loads(final)
    log = read(logs / (run + '.log'))
    lines = log.splitlines()
    owner = status['supervisor']
    expected = dict(run=run, supervisor=owner, returncode=0, exit_sha256=exit_pin)
    header = dict(run=run, plan=pin, supervisor=owner, start=status['start'])
    locked = dict(header, pid=status['pid'], start=result['start'])
    require(type(owner) is int and owner > 0 and type(status['pid']) is int
            and status['pid'] > 0 and owner != status['pid']
            and wait == encode(expected) + b'\n'
            and final == encode(dict(header, pid=status['pid'], end=status['end'],
                                     code=0, cause=None, log_sha256=sha(log))) + b'\n'
            and lines[0] == encode(header)
            and lines[-2:] == [f'Done {run} {receipt}'.encode(), b'Exit 0']
            and read(out / 'lock.json') == encode(locked) + b'\n'
            and encode({k: result[k] for k in locked}) == encode(locked), 'First exit')
    return result, status


def audit(root, run, pin, witnesses, guard):
    """Reopen under the consumer locks after external wait. No teacher calls."""
    start = time.monotonic()
    guard()
    doc = plan(root, run, pin)
    result, status = terminal(root, doc, pin, witnesses)
    ref, report = parents(root, doc)
    data = result['output']
    require(teacher_key(data['teacher']) == teacher_key(ref.teacher), 'Teacher identity')
    resources(result, status, report)
    claim = read(claim_path(root, ref))
    require(sha(claim) == data['claim']
            and claim == encode(dict(plan=pin, run=run, anchor=ref.anchor)) + b'\n',
            'First claim')

    part = Segment(root / 'results' / run / 'vectors', data['record'], data['segment'])
    rest, end, _, _ = layout(ref, [part])
    info = first_observation(ref, report, part, data['extension_s'])
    durations = list(map(seconds, data['windows_s']))
    require(math.fsum(durations) <= info['extension_s'], 'Window totals')
    residuals = []
    with ref.source.open('rb') as stream:
        for step, mark, wall in zip(rest[:end], part.record['marks'], durations, strict=True):
            guard()
            texts = read_window(stream, ref.plan, *step)
            extension_block(part.folder, step, mark, texts)
            raw = read(part.folder / f'document-{step[0]:07d}.json')
            require(sha(raw) == mark, 'Window pin')
            span = seconds(json.loads(raw)['row']['seconds'])
            require(span <= wall, 'Window time')
            residuals.append(wall - span)
    guard()
    layout(ref, [part])
    plan(root, run, pin)
    terminal(root, doc, pin, witnesses)
    info.update(audit_s=time.monotonic() - start, window_residuals_s=residuals,
                free_bytes_before_audit=report['free_bytes'])
    return part, info
