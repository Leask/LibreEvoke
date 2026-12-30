"""First successor only. Caller holds both locks and owns external approvals."""

import json
import math
import re
import time

from l3_dense_admit import package
from l3_dense_inventory import read_window, samples
from l3_dense_pilot import read, schedule, sync_dir
from l3_supply import require
from l3_supply_run import encode, save, sha
from l3_train_guard import GIB, digest
import l3_wemm_first as first
from l3_wemm_cost import BUFFER, ROWS, WIDTH_BYTES, first_observation
from l3_wemm_first import LIMIT, seconds
from l3_wemm_stream import (
    POLICY, Segment, extend, extension_block, layout, teacher_key,
)


FIRST = '35ee7966e9ccca004e466c13a2fe8992a0c67243891d8faaf40ef6b8c51b5af9'


def choose(n, result, status, audit):
    """Charge all first CPU again; a forecast is neither a limit nor a grant."""
    data = result['output']
    parent = data['record']
    rest = schedule(n, samples(n))
    begin = parent['end']
    require(type(begin) is int and begin == 18 and parent['begin'] == 0
            and parent['rows'] == sum(b - a for a, b in rest[:begin]) == ROWS
            and audit['segment'] == data['segment'] == sha(encode(parent))
            and audit['authorized'] is False, 'Predecessor')
    current = seconds(audit['reference_s'])
    reference = seconds(audit['pilot_s'])
    require(audit['over_screen'] is False and current <= BUFFER * reference
            and current / reference == audit['ratio_to_pilot'], 'First over screen')
    overheads = audit['window_residuals_s']
    require(len(overheads) == len(data['windows_s']) == begin
            and all(type(x) in (int, float) and 0 <= x < LIMIT for x in overheads),
            'Window residuals')
    fixed = seconds(status['end'] - status['start']
                    - math.fsum(map(seconds, data['windows_s'])))
    extra = max(seconds(audit['audit_s']), seconds(result['admit_s']))
    rate = BUFFER * max(reference, current) / ROWS
    rows = 0
    candidate = None
    for end, (a, b) in enumerate(rest[begin:], begin + 1):
        rows += b - a
        work = rate * rows + max(overheads) * (end - begin)
        wall = fixed + extra + work
        cpu = seconds(result['cpu_s']) + extra + work
        if rows > ROWS or max(cpu, wall) >= LIMIT:
            break
        candidate = dict(request=[data['segment'], begin, end], rows=rows,
                         outstanding=n - 2 * ROWS, wall_s=wall, cpu_s=cpu,
                         floor=16 * GIB + (n - 2 * ROWS) * WIDTH_BYTES,
                         fixed_s=fixed, extra_s=extra, work_s=work)
    require(candidate is not None, 'No feasible successor')
    return candidate


def previous(root, prior):
    run, pin, *triple = prior
    doc = first.plan(root, run, pin)
    require(doc['package'] == FIRST, 'First package')
    result, status = first.terminal(root, doc, pin, triple)
    return doc, result, status


def proposal(root, prior, guard):
    """Freeze a full independent audit before choosing any worker or run."""
    run, pin, *triple = prior
    part, audit = first.audit(root, run, pin, triple, guard)
    doc, result, status = previous(root, prior)
    inventory, mark, _ = doc['inventory']
    raw = read(root / 'results' / inventory / 'receipt.json')
    require(sha(raw) == mark and audit['segment'] == part.pin, 'First inventory')
    n = json.loads(raw)['result']['source']['unique']
    run, mark, _ = doc['pilot']
    pilot = root / 'results' / run
    raw = read(pilot / 'receipt.json')
    require(sha(raw) == mark, 'Pilot drift')
    spans = []
    marks = json.loads(raw)['result']['pilot']['manifests']
    for a, value in zip(samples(n), marks, strict=True):
        window = read(pilot / 'vectors' / f'document-{a:07d}.json')
        require(sha(window) == value, 'Pilot timing')
        spans.append(seconds(json.loads(window)['row']['chars']['seconds']))
    audit['pilot_s'] = math.fsum(spans)
    budget = choose(n, result, status, audit)
    require(audit['free_bytes_before_audit'] >= budget['floor'], 'Review disk')
    guard()
    return dict(prior=list(prior), audit=audit, inventory=doc['inventory'],
                pilot=doc['pilot'], budget=budget, reviewed=time.time())


def name(run):
    require(re.fullmatch(r'tj35[0-9]{2}', run), 'Successor identity')


def plan(root, run, pin):
    name(run)
    raw = read(root / 'logs' / (run + '.plan.json'))
    doc = json.loads(raw)
    require(sha(raw) == pin and raw == encode(doc) + b'\n' and doc['run'] == run
            and type(doc['cpu']) is int and doc['cpu'] >= 0
            and set(doc) == {'run', 'cpu', 'package', 'prior', 'audit', 'reviewed',
                             'inventory', 'pilot', 'budget'}, 'Successor plan')
    parent, _, status = previous(root, doc['prior'])
    code = root / 'code' / run
    old = root / 'code' / parent['run']
    reviewed = seconds(doc['reviewed'])
    require(reviewed <= time.time() and seconds(doc['audit']['audit_s'])
            <= reviewed - seconds(status['end']), 'Review chronology')
    require(all(doc[k] == parent[k] for k in ('inventory', 'pilot'))
            and package(code) == doc['package']
            and all(digest(code / f.name) == digest(f) for f in old.iterdir()),
            'Successor lineage')
    return doc


def stamp(root, ref, begin):
    # A different process, package, receipt or shorter end cannot claim again.
    key = sha(encode([ref.spec.digest, ref.teacher['revision'], POLICY, begin]))
    return root / 'logs' / ('successor-' + key + '.claim.json')


def intent(doc, pin, ref):
    return dict(plan=pin, run=doc['run'], anchor=ref.anchor, request=doc['budget']['request'])


def readback(root, ref, run, data, prefix, guard):
    """Check independent file bytes, input identity and nested timings."""
    part = Segment(root / 'results' / run / 'vectors', data['record'], data['segment'])
    chain = [*prefix, part]
    rest, end, _, _ = layout(ref, chain)
    require(teacher_key(data['teacher']) == teacher_key(ref.teacher), 'Teacher identity')
    residuals, compute = [], []
    spans = list(map(seconds, data['windows_s']))
    require(math.fsum(spans) <= seconds(data['extension_s']), 'Extension time')
    steps = rest[part.record['begin']:end]
    with ref.source.open('rb') as stream:
        for step, pin, span in zip(steps, part.record['marks'], spans, strict=True):
            guard()
            texts = read_window(stream, ref.plan, *step)
            extension_block(part.folder, step, pin, texts)
            raw = read(part.folder / f'document-{step[0]:07d}.json')
            require(sha(raw) == pin, 'Window drift')
            measured = seconds(json.loads(raw)['row']['seconds'])
            require(measured <= span, 'Window timing')
            compute.append(measured)
            residuals.append(span - measured)
    guard()
    layout(ref, chain)
    return part, residuals, math.fsum(compute)


def reopen(root, doc, guard):
    """Recompute the frozen request. No model or GPU access here."""
    guard()
    parent, result, status = previous(root, doc['prior'])
    ref, report = first.parents(root, parent)
    first.resources(result, status, report)
    data = result['output']
    claim = read(first.claim_path(root, ref))
    expected = dict(plan=doc['prior'][1], run=parent['run'], anchor=ref.anchor)
    require(sha(claim) == data['claim'] and claim == encode(expected) + b'\n', 'First claim')
    part, residuals, _ = readback(root, ref, parent['run'], data, [], guard)
    audit = first_observation(ref, report, part, data['extension_s'])
    stored = doc['audit']
    audit.update(pilot_s=report['compute']['reference_s'], window_residuals_s=residuals,
                 audit_s=seconds(stored['audit_s']),
                 free_bytes_before_audit=stored['free_bytes_before_audit'])
    require(encode(stored) == encode(audit), 'Review drift')
    budget = choose(ref.spec.unique, result, status, audit)
    require(encode(doc['budget']) == encode(budget)
            and type(stored['free_bytes_before_audit']) is int
            and stored['free_bytes_before_audit'] >= budget['floor'], 'Request drift')
    previous(root, doc['prior'])
    return ref, part, report


def produce(root, doc, pin, ref, part, loader, guard):
    budget = doc['budget']
    request = budget['request']
    require(request[0] == part.pin and request[1] == part.record['end']
            and 0 < budget['rows'] <= ROWS, 'Successor boundary')
    guard()
    path = stamp(root, ref, request[1])
    mark = save(path, intent(doc, pin, ref))
    sync_dir(path.parent)
    guard()
    before = time.monotonic()
    teacher, meta = loader()
    load_s = time.monotonic() - before
    guard()
    intervals = []
    before = time.monotonic()
    folder = root / 'results' / doc['run'] / 'vectors'
    record = extend(ref, [part], request, folder, teacher, meta, guard, intervals=intervals)
    elapsed = time.monotonic() - before
    require(record['rows'] == budget['rows'], 'Row accounting')
    return dict(claim=mark, record=record, segment=sha(encode(record)), teacher=meta,
                windows_s=intervals, extension_s=elapsed), load_s


def audit(root, run, pin, witnesses, guard):
    """Independent post-wait consumer. Does not authorize another producer."""
    before = time.monotonic()
    guard()
    doc = plan(root, run, pin)
    result, status = first.terminal(root, doc, pin, witnesses)
    ref, part, report = reopen(root, doc, guard)
    budget = doc['budget']
    report = dict(report, pilot=dict(end=doc['reviewed']),
                  work=dict(free_floor_plus_payload=budget['floor']))
    first.resources(result, status, report)
    data = result['output']
    r = data['record']
    request = budget['request']
    claim = read(stamp(root, ref, request[1]))
    require(sha(claim) == data['claim'] and claim == encode(intent(doc, pin, ref)) + b'\n'
            and encode([r['parent'], r['begin'], r['end']]) == encode(request)
            and r['rows'] == budget['rows'], 'Successor claim')
    last, residuals, compute = readback(root, ref, run, data, [part], guard)
    guard()
    plan(root, run, pin)
    first.terminal(root, doc, pin, witnesses)
    wall = status['end'] - status['start']
    return (part, last), dict(segment=last.pin, rows=r['rows'], reference_s=compute,
                              wall_s=wall, window_residuals_s=residuals,
                              over_forecast=wall > budget['wall_s']
                              or result['cpu_s'] > budget['cpu_s'],
                              audit_s=time.monotonic() - before, authorized=False)


def observe(root, run, proc):
    """Called by the outside launcher, never the producer or its supervisor."""
    name(run)
    code = proc.wait()
    logs = root / 'logs'
    status = logs / (run + '.exit.json')
    pin = digest(status) if status.is_file() else None
    mark = save(logs / (run + '.wait.json'),
                dict(run=run, supervisor=proc.pid, returncode=code, exit_sha256=pin))
    sync_dir(logs)
    require(code == 0 and pin is not None, 'Successor failed')
    return mark
