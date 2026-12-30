"""Read-only L3.6r consumer for the interrupted stream; no producer imports."""

from itertools import islice
import json
import os
from pathlib import Path
import re

import numpy as np

from l3_accept_verify import PREFIXES
from l3_lex_verify import raw
from l3_stage_check import EXTENSION, bounds
from l3_stage_wait import digest
from l3_stream import Semantic
from l3_stream_audit import Fingerprint, verify
from l3_supply import require
from l3_supply_run import encode, sha
import l3_train_lineage as chain
import l3_train_terminal as corpus


PIN = 'c2cf839f88d4296c5e165d42ee3e4bc0105e713449115f2ad82b14a22e769218'
LOCK = '84b184596feb272abb5c5eee3cf386ed0637993f9681a0026e5ac5b3bed320c5'
PRIOR = '616c605025098148063dc85d85dc242857f8bb14b37e268ad73f286ef3bc81d6'
PIDS = (16571, 16641, 16661)
TERMINALS = ('receipt.json', 'done.json')


def released():
    """Call under both original locks. Fail on PID reuse or hidden process state."""
    proc = Path('/proc')
    require((proc / 'self').resolve() == proc / str(os.getpid()), 'Process visibility')
    for pid in PIDS:
        try:
            (proc / str(pid)).stat()
        except FileNotFoundError:
            continue
        raise ValueError('Producer present')


def load(path, pin):
    data = raw(path)
    require(sha(data) == pin, 'External pin')
    doc = json.loads(data)
    require(encode(doc) + b'\n' == data, 'Canonical receipt')
    return doc


def terminal(root, receipt, exit_pin):
    """The launch lock fixes all non-outcome fields independently of result pins."""
    base = root / 'results' / chain.RUN
    logs = root / 'logs'
    for name in (chain.RUN, chain.OLD, chain.FIRST, 'ta3103', 'tb3101',
                 'L3', 'supply', 'tf3001', 'f3001'):
        require(not os.path.lexists(logs / (name + '.stop'))
                and not os.path.lexists(root / 'results' / name / 'failure.json'),
                'Stopped ancestor')
    require({p.name for p in logs.glob(chain.RUN + '.*')}
            == {chain.RUN + x for x in ('.log', '.exit.json', '.wait.json')},
            'Recovery log inventory')
    lock = load(base / 'lock.json', LOCK)
    info = load(base / 'receipt.json', receipt)
    status = load(logs / (chain.RUN + '.exit.json'), exit_pin)
    require(raw(base / 'done.json') == encode(dict(sha256=receipt)) + b'\n'
            and all(info[k] == value for k, value in lock.items())
            and lock['stage'] == 'L3.3 recovery' and lock['run'] == chain.RUN
            and lock['package'] == PIN and lock['evidence'] == chain.EVIDENCE
            and lock['cap'] == chain.LIMIT and lock['charged'] == chain.CHARGED
            and lock['supervisor'] == PIDS[1] and lock['pid'] == PIDS[2]
            and lock['cpu'] == [3] and lock['offline'] is True
            and lock['clearml_tcp'] is False and info['tests'] == 26, 'Worker')
    files = corpus.files(root / 'code' / chain.RUN)
    require(lock['code'] == files and sha(encode(files)) == PIN
            and set(lock['parent_packages']) == {'f3001', 'tf3001'}, 'Package')
    for name, pin in lock['parent_packages'].items():
        require(sha(encode(corpus.files(root / 'code' / name))) == pin, 'Ancestry')
    log = raw(logs / (chain.RUN + '.log'))
    lines = log.splitlines()
    header = dict(run=chain.RUN, supervisor=PIDS[1], cpu=3,
                  start=status['start'], package=PIN, cause=None)
    require(lines[0] == encode(header)
            and lines[-2:] == [f'Done {chain.RUN} {receipt}'.encode(), b'Exit 0']
            and status == dict(header, pid=PIDS[2], end=status['end'], code=0,
                               log_sha256=sha(log)), 'Supervisor')
    # Unique canonical outside wait. The only variable is the external exit pin.
    wait = dict(run=chain.RUN, supervisor=PIDS[1], returncode=0, exit_sha256=exit_pin)
    require(raw(logs / (chain.RUN + '.wait.json')) == encode(wait) + b'\n',
            'Independent wait')
    result = info['result']
    require(1798586931 < status['start'] <= lock['start'] < status['end']
            and 0 < status['end'] - status['start'] < chain.LIMIT
            and 0 < result['recovery']['prefix_seconds'] <= info['elapsed'] < chain.LIMIT
            and 0 < info['cpu_seconds'] < chain.LIMIT
            and 0 < info['peak_kib'] < 10 * 2 ** 20
            and 0 < result['peak_cuda'] < 20 * 2 ** 30, 'Limits')
    require(all(result[k] == v for k, v in corpus.IDENTITY.items())
            and result['pilot'] == corpus.PILOT and result['restored'] == 1280,
            'Encoder identity')
    return result


def validate(full, seen, prefix):
    marks = full['manifests']
    recovery = full['recovery']
    require(full['docs'] == chain.TOTAL and len(marks) == len(chain.STARTS)
            and len(prefix) == chain.CUT and marks[:chain.CUT] == prefix
            and sha(encode(marks)) == full['stream']
            and all(re.fullmatch('[a-f0-9]{64}', m) for m in marks), 'Stream')
    first = chain.STARTS[chain.CUT]
    require(recovery['evidence'] == chain.EVIDENCE and recovery['prior'] == PRIOR
            and recovery['prefix'] == seen['all'] == sha(encode(prefix))
            and recovery['cap'] == chain.LIMIT and recovery['charged'] == chain.CHARGED
            and recovery['first'] == first and recovery['suffix_rows'] == chain.TOTAL - first
            and recovery['suffix_shards'] == len(marks) - chain.CUT
            and recovery['suffix_encoded'] == full['encoded'] - seen['stats']['fresh']
            and recovery['suffix_reused'] == full['reused'] - seen['stats']['reused']
            and min(recovery['suffix_encoded'], recovery['suffix_reused']) >= 0
            and recovery['suffix_encoded'] + recovery['suffix_reused']
            <= recovery['suffix_rows'], 'Recovery totals')
    for length, pin in EXTENSION.items():
        require(0 < length < chain.CUT and sha(encode(marks[1:length + 1])) == pin,
                'Historical digest list')


def inventories(results):
    chain.inventory(results / chain.FIRST, chain.STARTS[:1], TERMINALS)
    chain.inventory(results / chain.OLD, chain.STARTS[1:chain.CUT])
    chain.inventory(results / chain.RUN, chain.STARTS[chain.CUT:], TERMINALS)


def payload(results, full, guard):
    """Account for every byte before the independent semantic replay."""
    inventories(results)
    parts = []
    low = high = changed = removed = 0
    size = 0
    for i, pin in enumerate(full['manifests']):
        if not i % 32:
            guard()
        start = chain.STARTS[i]
        folder = results / chain.owner(i)
        path = folder / f'rows-{start:07d}.npz'
        item = load(path.with_suffix('.json'), pin)
        count = min(chain.BLOCK, chain.TOTAL - start)
        names = {'start', 'count', 'postings', 'bytes', 'fresh', 'reused'}
        require(set(item) == names | {'tokens', 'sha256'}
                and all(type(item[k]) is int and item[k] >= 0 for k in names)
                and item['start'] == start and item['count'] == count
                and item['fresh'] + item['reused'] <= count
                and re.fullmatch('[0-9a-f]{64}', item['tokens']), 'Position')
        size += item['bytes']
        require(size < 3 * 2 ** 30 and path.stat().st_size == item['bytes'] > 0
                and digest(path) == item['sha256'], 'Payload')
        parts.append(item)
        if i in PREFIXES:
            require(sha(encode(parts[1:])) == PREFIXES[i], 'Historical objects')
        a, b, c, d = bounds(count, item['postings'])
        low, high, changed, removed = low + a, high + b, changed + c, removed + d
    require(len(parts) == len(chain.STARTS) and max(PREFIXES) < chain.CUT
            and full['bytes'] == size and all(
                sum(p[k] for p in parts) == full[v] for k, v in (
                    ('count', 'docs'), ('postings', 'postings'),
                    ('fresh', 'encoded'), ('reused', 'reused'))), 'Full totals')
    return dict(rows=full['docs'], shards=len(parts), bytes=size, postings=full['postings'],
                fresh=full['encoded'], reused=full['reused'],
                local_aliases=full['docs'] - full['encoded'] - full['reused'],
                saturated_min=low, saturated_max=high, d96_changed_min=changed,
                d96_removed_min=removed, stream=full['stream'], status='review_only')


def read(root, receipt, exit_pin, guard):
    guard()
    released()
    seen, prefix = chain.ancestry(root)
    full = terminal(root, receipt, exit_pin)
    validate(full, seen, prefix)
    stats = payload(root / 'results', full, guard)
    guard()
    require(terminal(root, receipt, exit_pin) == full
            and chain.ancestry(root) == (seen, prefix), 'Source drift')
    released()
    return full, stats


def assemble(results, full, tokens, replay, census, guard):
    """Replay a previously verified stream, preserving rows across all owners."""
    marks = full['manifests']
    require(len(marks) == len(chain.STARTS) and full['docs'] == chain.TOTAL
            and sha(encode(marks)) == full['stream'], 'Stream identity')
    inventories(results)
    original = Fingerprint()

    def stream():
        total = 0
        for i, start in enumerate(chain.STARTS):
            guard()
            count = min(chain.BLOCK, chain.TOTAL - start)
            folder = results / chain.owner(i)
            side, ptr, keys, half = corpus.shard(folder, start, count, marks[i])
            replay.accept(side, list(islice(tokens, count)), ptr, keys, half)
            original.update(np.diff(ptr), keys, half)
            total += side['bytes']
            yield start, ptr, keys, half
        require(not list(islice(tokens, 1)) and total == full['bytes'] < 3 * 2 ** 30,
                'Stream completion')

    index = Semantic(stream(), chain.TOTAL, order=full['order'])
    stats = replay.finish(census, full)
    require(np.array_equal(replay.df, original.df), 'Posting frequencies')
    replay.first.clear()
    tiles = verify(index, original, guard)
    require(all(stats[key] == full['recovery'][key] for key in
                ('support_drift', 'amplitude_drift')), 'Independent drift counts')
    return dict(replay=stats, tiles=tiles, order=index.order, stream=full['stream'])


def audit(root, receipt, exit_pin, tokens, replay, census, guard):
    """Document materialization only. Any nonzero drift remains a veto."""
    full, before = read(root, receipt, exit_pin, guard)
    details = assemble(root / 'results', full, tokens, replay, census, guard)
    require(read(root, receipt, exit_pin, guard) == (full, before), 'Late mutation')
    return dict(**details, recovery=full['recovery'], extension=receipt,
                exit_pin=exit_pin, pilot=corpus.PILOT, scored=False)
