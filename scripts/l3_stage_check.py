"""Read-only L3.3 terminal cross-check. Does not admit or start a job."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


WAITER = '06acc2724d81f408c87867f34f5b645c3198350605adab08d26c943f66758318'
PRODUCERS = (311316, 311323)
EXTENSION = {
    272: 'bfbaab80d42eb0e45261a6f51125befa00bda6c4d8071b72db64371be7ef498f',
    442: '45eebf4cf459abb40b830f9e06c9b5a56840c912e192ccf1603aeb04ecfb0367',
    457: 'd2750e46116ba1714f385e9190292f00de6f29951fef47e623d2c5b5c8ea32eb',
    459: '67db94b01b8c4c39fff5e0a43c986b7aa58a20511f52c4845c5982168f9ca2ea',
    467: 'e197c5655d95a2a0efec486d1e50404768ccde3040ed99e033638802a0404cab',
    481: 'f9101af7b13719258fc83105ef6e6eb31f30459dd9f0ee7b8c9e868773600dda',
}


def finished():
    """Fail closed on PID reuse or inaccessible procfs. Do not signal either PID."""
    if Path('/proc/self').resolve() != Path('/proc') / str(os.getpid()):
        raise ValueError('Process visibility')
    for pid in PRODUCERS:
        try:
            (Path('/proc') / str(pid)).stat()
        except FileNotFoundError:
            continue
        raise ValueError('Producer still present')


def bounds(n, postings):
    """Bounds from block totals only, without inspecting the sparse codes."""
    if not (n > 0 and n <= postings <= 192 * n):
        raise ValueError('Posting bounds')
    missing = 192 * n - postings
    excess = max(0, postings - 96 * n)
    return (max(0, n - missing), n - (missing + 190) // 191,
            (excess + 95) // 96, excess)


def reconcile(stage, root, full, block, guard):
    marks = full['manifests']
    for n, pin in EXTENSION.items():
        # Unlike the two object witnesses, these are hashes of digest lists.
        observed = hashlib.sha256(stage.encode(marks[1:n + 1])).hexdigest()
        stage.check(n < len(marks) and observed == pin, 'Historical extension')

    rows = size = postings = fresh = reused = 0
    low = high = changed = removed = 0
    limit = 3 * 2 ** 30
    for i, pin in enumerate(marks):
        if i % 32 == 0:
            guard()
        base = root / 'results' / ('te3301' if i else 'td3301')
        path = base / f'rows-{rows:07d}.npz'
        data = stage.read(path.with_suffix('.json'), pin)
        item = json.loads(data)
        count = min(block, full['docs'] - rows)
        names = ('start', 'count', 'postings', 'bytes', 'fresh', 'reused')
        stage.check(data == stage.encode(item) + b'\n'
                    and all(type(item[k]) is int and item[k] >= 0 for k in names)
                    and item['start'] == rows and item['count'] == count > 0
                    and count <= item['postings'] <= 192 * count
                    and item['fresh'] + item['reused'] <= count, 'Position')
        size += item['bytes']
        stage.check(size < limit and path.stat().st_size == item['bytes'] > 0
                    and stage.digest(path) == item['sha256'], 'Payload')
        a, b, c, d = bounds(count, item['postings'])
        low += a
        high += b
        changed += c
        removed += d
        rows += count
        postings += item['postings']
        fresh += item['fresh']
        reused += item['reused']
    stage.check((rows, size, postings, fresh, reused) == (
        full['docs'], full['bytes'], full['postings'], full['encoded'], full['reused']),
        'Totals')
    return dict(rows=rows, shards=len(marks), bytes=size, postings=postings,
                fresh=fresh, reused=reused, local_aliases=rows - fresh - reused,
                saturated_min=low, saturated_max=high, d96_changed_min=changed,
                d96_removed_min=removed, stream=full['stream'], status='review_only')


def observe(stage, root, tx, pins):
    stage.check(tx.startswith('tx'), 'Custodian layout')
    stage.arguments(tx, pins)
    with stage.review(root):
        finished()
        paths = stage.layout(root, tx)
        original = sys.path[:]
        try:
            sys.path[:0] = paths
            import l3_accept_verify as evidence
            from l3_dense_job import health

            def guard():
                health(tx, [])
                evidence.available(root, tx, pins)

            guard()
            end = json.loads(stage.read(root / 'logs/te3301.exit.json', pins[1]))
            stage.check(end['pid'] == PRODUCERS[1], 'Producer identity')
            full = evidence.parents(root, pins)
            summary = reconcile(stage, root, full, evidence.corpus.BLOCK, guard)
            # Count independent predictions beyond the first for each non-cache key.
            extra_hits = summary['reused'] - full['restored']
            repeated = evidence.DUPLICATES - summary['local_aliases'] - extra_hits
            stage.check(extra_hits >= 0 and 0 <= repeated <= summary['fresh'],
                        'Duplicate accounting')
            stage.check(evidence.parents(root, pins) == full
                        and stage.layout(root, tx) == paths, 'Changed provenance')
            guard()
            finished()
            return dict(summary, cross_shard_reencodes=repeated,
                        receipt_sha256=pins[0], exit_sha256=pins[1])
        finally:
            sys.path[:] = original


def verify_source(path, expected):
    if not path.is_file() or path.resolve() != path:
        raise ValueError('Review source')
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Review digest')


if __name__ == '__main__':
    base = Path.home() / 'Working/LibEvoke/L3'
    if not (sys.flags.isolated and sys.dont_write_bytecode
            and Path(sys.executable) == base.parent / 'L1/L1-venv/bin/python'):
        raise ValueError('Isolated review')
    fingerprint, name, receipt, status = sys.argv[1:]
    script = Path(__file__)
    verify_source(script, fingerprint)
    helper = script.with_name('l3_stage_wait.py')
    verify_source(helper, WAITER)
    spec = importlib.util.spec_from_file_location('l3_stage_wait', helper)
    waiter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(waiter)
    clean = waiter.environment([])
    os.environ.clear()
    os.environ.update(clean)
    print(waiter.encode(observe(waiter, base, name, [receipt, status])).decode())
