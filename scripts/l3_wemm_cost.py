"""Offline accounting after both WeMM producers have been independently closed.

This is not a launcher. The caller holds the usual two locks, supplies
external terminal pins, and keeps the original 24-file pilot package.
"""

import json
import math
import shutil

from l3_dense_batches import screen
from l3_dense_inventory import BLOCK, samples
from l3_dense_pilot import read, schedule
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_guard import GIB
from l3_wemm_stream import POLICY, open_reference, outer_exit

ROWS = 16 * BLOCK
WIDTH_BYTES = 4096 * 4
BUFFER = 1.35


def geometry(n):
    """Logical payload only. Do not charge the pilot slots a second time."""
    require(type(n) is int and n >= 2 * ROWS, 'Slot population')
    completed = samples(n)
    rest = schedule(n, completed)
    sizes = [b - a for a, b in rest]
    require(len(completed) == 16 and sum(sizes) == n - ROWS, 'Inventory')
    end = used = 0
    while used < ROWS:
        used += sizes[end]
        end += 1
    require(used == ROWS, 'First continuation boundary')
    added = (n - ROWS) * WIDTH_BYTES
    full = n * WIDTH_BYTES
    return dict(
        remaining=n - ROWS, windows=len(rest),
        batches=sum((rows + 3) // 4 for rows in sizes),
        batch_remainders=[rows % 4 for rows in sizes if rows % 4],
        first_rows=used, first_end=end,
        first_ranges=[list(w) for w in rest[:end]],
        write_bytes=added, verify_bytes=2 * added, seal_bytes=full,
        logical_bytes=3 * added + full, new_window_fsyncs=3 * len(rest),
        pilot_read_per_open=ROWS * WIDTH_BYTES,
        free_floor_plus_payload=16 * GIB + added)


def profile(plan, metrics, segments, fixed_s, window_s, seal_s):
    """Scenario with separately supplied costs, not inferred from pilot residuals.

    fixed_s includes supervisor, mapping, repeated pilot checks, loading and
    segment acceptance. window_s includes steady non-forward I/O and checks.
    seal_s includes the independent last read. Scoring is not included.
    """
    require(type(segments) is int and 1 <= segments <= plan['windows'], 'Segments')
    for x in (fixed_s, window_s, seal_s):
        require(type(x) in (int, float) and math.isfinite(x) and x >= 0., 'Costs')
    fixed = fixed_s * segments
    other = window_s * plan['windows']
    total = math.fsum([metrics['buffered_compute_s'], fixed, other, seal_s])
    require(math.isfinite(total), 'Nonfinite projection')
    return dict(segments=segments, recurring_s=fixed, nonforward_s=other,
                seal_s=seal_s, projected_s=total,
                pilot_reread_bytes=segments * plan['pilot_read_per_open'])


def _seconds(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0.,
            'Positive interval')
    return value


def _account(doc, status):
    data = json.loads(status)
    start, end = _seconds(data['start']), _seconds(data['end'])
    worker = _seconds(doc['elapsed'])
    # The frozen worker starts its timer before sources() and offline(),
    # then writes the wall timestamp. Only the probe and pilot are post-lock.
    locked = _seconds(doc['start'])
    require(start <= locked < end and worker < end - start, 'Worker interval')
    if doc.get('inventory'):
        info = doc['result']
        needed = _seconds(info['teacher']['probe']['seconds']) + _seconds(info['pilot']['wall_seconds'])
        require(needed <= min(end - locked, worker), 'Post-lock interval')
    return dict(start=start, end=end, supervisor_s=end - start, worker_s=worker,
                post_lock_s=end - locked,
                cpu_s=_seconds(doc['cpu_seconds']), peak_kib=doc['peak_kib'],
                peak_cuda_bytes=doc['peak_cuda'])


def _timing(n, result, rows, worker):
    pilot = result['pilot']
    stored = pilot['screen']
    require(encode(screen(rows, n)) == encode(stored), 'Screen drift')
    chars = [_seconds(row['chars']['seconds']) for row in rows]
    token = [_seconds(row['tokens']['seconds']) for row in rows if row['tokens']]
    ref, challenger = math.fsum(chars), math.fsum(token)
    window = _seconds(pilot['wall_seconds'])
    require(math.fsum(chars + token) <= window
            and window + _seconds(result['teacher']['probe']['seconds']) <= worker,
            'Nested intervals')
    per_slot = ref / ROWS
    buffered = BUFFER * per_slot * (n - ROWS)
    require(math.isclose(buffered, stored['buffered_compute_hours'] * 3600,
                         rel_tol=1.e-14, abs_tol=0.), 'Projection drift')
    return dict(reference_s=ref, reference_range_s=[min(chars), max(chars)],
                reference_by_parity_s=[math.fsum(chars[j::2]) for j in (0, 1)],
                paired=len(token), paired_token_s=challenger,
                veto=stored['veto'], challenger_review=stored['review'],
                window_wall_s=window, mixed_residual_s=window - math.fsum(chars + token),
                outside_windows_s=worker - window, reference_per_slot_s=per_slot,
                raw_compute_s=per_slot * (n - ROWS), buffered_compute_s=buffered,
                first_review_compute_s=BUFFER * ref)


def first_observation(ref, report, segment, extension_s):
    """Compare a separately authenticated first segment to the locked pilot.

    Time only extend(), not admission, teacher loading or final sealing.
    The caller still has to authenticate every file and both terminal records.
    """
    plan = geometry(ref.spec.unique)
    require(report['anchor'] == ref.anchor and report['policy'] == POLICY
            and plan == report['work'] and segment.record['anchor'] == ref.anchor
            and segment.record['parent'] == ref.anchor and segment.record['begin'] == 0
            and segment.record['policy'] == POLICY and segment.record['rows'] == ROWS
            and segment.record['end'] == plan['first_end']
            and segment.record['ranges'] == plan['first_ranges']
            and sha(encode(segment.record)) == segment.pin, 'First range')
    times = []
    for (a, b), pin in zip(plan['first_ranges'], segment.record['marks'], strict=True):
        raw = read(segment.folder / f'document-{a:07d}.json')
        require(sha(raw) == pin, 'Timing sidecar')
        row = json.loads(raw)['row']
        require(row['policy'] == POLICY and row['start'] == a and row['count'] == b - a,
                'Window identity')
        times.append(_seconds(row['seconds']))
    compute = math.fsum(times)
    require(compute <= _seconds(extension_s), 'Extension time')
    reference = _seconds(report['compute']['reference_s'])
    return dict(anchor=ref.anchor, segment=segment.pin, reference_s=compute,
                extension_s=extension_s, residual_s=extension_s - compute,
                over_screen=compute > BUFFER * reference, ratio_to_pilot=compute / reference,
                authorized=False)


def review(root, package, inventory, pilot, exits):
    """Independently admit both parents; read no queries, load no model."""
    return reviewed(root, package, inventory, pilot, exits)[1]


def reviewed(root, package, inventory, pilot, exits):
    """Return the authenticated reference too; do not repeat the corpus scan."""
    ref = open_reference(root, package, inventory, pilot, exits)
    n = ref.spec.unique
    plan = geometry(n)
    rows, observations = [], []
    for start, pin in zip(samples(n), ref.marks, strict=True):
        raw = read(ref.pilot / f'document-{start:07d}.json')
        require(sha(raw) == pin, 'Window drift')
        packet = json.loads(raw)
        row = packet['row']
        rows.append(row)
        sizes = packet['lengths']
        observations.append(dict(start=start, max_tokens=max(sizes), tokens=sum(sizes),
                                 padded=row['chars']['padded'], token_first=row['token_first'],
                                 seconds=row['chars']['seconds']))

    stages = []
    for job, wait in zip((inventory, pilot), exits, strict=True):
        doc = outer_exit(root, package, job, wait)
        raw = read(root / 'logs' / (job[0] + '.exit.json'))
        require(sha(raw) == job[2], 'Supervisor drift')
        stages.append(_account(doc, raw))
    require(stages[0]['end'] <= stages[1]['start'], 'Overlapping producers')
    timing = _timing(n, doc['result'], rows, stages[1]['worker_s'])
    free = shutil.disk_usage(root).free
    report = dict(anchor=ref.anchor, package=package, policy=POLICY, inventory=stages[0],
                 pilot=stages[1], windows=observations, compute=timing, work=plan,
                 free_bytes=free, payload_floor_met=free >= plan['free_floor_plus_payload'],
                 first_request=[ref.anchor, 0, plan['first_end']], authorized=False)
    return ref, report
