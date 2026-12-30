"""Evidence for two independent L3.6 CPU jobs. Never authorize a ranking."""

import json
import os
import re

import l3_train_terminal as corpus
from l3_lex_verify import raw
from l3_stream import ATOMS, TILE
from l3_supply import require
from l3_supply_run import encode, sha


TF_LOCK = 'fee6de909e93eb53784882f171dec460d3cbe453f246f9c326f361cbbb98fcd0'
TF_EXIT = '9e15ae5bda43d267f90c63709076bef73eeb93243974388d97e3c4083fe4dad4'
PREFIXES = {
    40: '218b0ed0168022d881cc8e24f917eb5b37cfb1f5da94cda2bcde577249586dcf',
    76: 'a79e2e4b8b03c1312d6d500f018e75c33a05d001dcf4df04efdabf5b55ff88ed',
}
TF_COUNTS = dict(rows=2303643, empty=31, postings=362467702, terms=2103263)
DUPLICATES = 2424
SUITE = ('test_l3_train_terminal', 'test_l3_train_replay',
         'test_l3_train_projection', 'test_l3_train_acceptance')
TESTS = 28


def limits(run):
    require(re.fullmatch('t[xy]36[0-9]{2}', run), 'Run')
    return (300, 420, 4) if run.startswith('tx') else (5400, 7200, 12)


def inputs(run, pins):
    limits(run)
    values = pins
    if run.startswith('ty'):
        require(len(pins) == 6 and re.fullmatch('tx36[0-9]{2}', pins[2]),
                'Projection owner')
        values = pins[:2] + pins[3:]
    else:
        require(len(pins) == 2, 'Custodian arguments')
    require(all(re.fullmatch('[0-9a-f]{64}', v) for v in values), 'External pins')


def available(root, run, pins):
    inputs(run, pins)
    for name in (run, 'td3301', 'te3301', 'f3001', 'tf3001', 'ta3103', 'tb3101', *pins[2:3]):
        require(not os.path.lexists(root / 'logs' / (name + '.stop'))
                and not os.path.lexists(root / 'results' / name / 'failure.json'),
                'Stopped ancestor')


def parents(root, pins):
    """Authenticate pre-existing evidence before either worker sees any source."""
    results = root / 'results'
    tf = results / 'tf3001'
    require(sha(raw(tf / 'lock.json')) == TF_LOCK
            and sha(raw(root / 'logs/tf3001.exit.json')) == TF_EXIT, 'TF terminal')
    lex = corpus.lexical_terminal(tf, corpus.LEXICAL)
    require(lex['census'] == corpus.CENSUS
            and sha(raw(results / 'f3001/receipt.json')) == corpus.CENSUS
            and json.loads(raw(results / 'f3001/done.json')) == dict(sha256=corpus.CENSUS),
            'Census')
    first = corpus.terminal(root, 'td3301', corpus.PILOT, corpus.PILOT_EXIT)
    full = corpus.terminal(root, 'te3301', *pins[:2])
    starts = range(0, corpus.TOTAL, corpus.BLOCK)
    marks = full['manifests']
    require(full['docs'] == corpus.TOTAL and full['restored'] == 1280
            and len(marks) == len(starts) and sha(encode(marks)) == full['stream']
            and full['pilot'] == corpus.PILOT
            and marks[0] == sha(encode(first['shard']) + b'\n'), 'Stream identity')
    corpus.inventory(results / 'td3301', starts[:1])
    corpus.inventory(results / 'te3301', starts[1:])
    # Old progress receipts hash a list of objects, not a list of digests.
    prefix = []
    for i in range(1, max(PREFIXES) + 1):
        data = raw(results / 'te3301' / f'rows-{starts[i]:07d}.json')
        side = json.loads(data)
        require(sha(data) == marks[i] and side['start'] == starts[i]
                and data == encode(side) + b'\n', 'Sidecar')
        prefix.append(side)
        if i in PREFIXES:
            require(sha(encode(prefix)) == PREFIXES[i], 'Observed prefix')
    return full


def decision(result, full, pins):
    """Preserve drift as evidence without converting a clean exit to approval."""
    stats, tiles = result['replay'], result['tiles']
    n, total = corpus.TOTAL, full['postings']
    require(result['scored'] is False and result['stream'] == full['stream']
            and result['order'] == full['order'] and result['pilot'] == corpus.PILOT
            and result['lexical_pin'] == corpus.LEXICAL and result['lexical'] == TF_COUNTS
            and (result['extension'], result['exit_pin'], result['projection'])
            == (pins[0], pins[1], pins[5]), 'Result identity')
    require(n == tiles['rows'] == stats['positions'] and tiles['nnz'] == total
            and tiles['tiles'] == (n + TILE - 1) // TILE
            and tiles['payload_bytes'] == 4 * (total + tiles['tiles'] * (ATOMS + 1))
            and stats['reused'] == full['reused'] >= stats['restored'] == 1280
            and stats['fresh'] == full['encoded']
            and n == stats['fresh'] + stats['reused'] + stats['local_aliases']
            and 0 <= stats['local_aliases'] <= stats['duplicates'] == DUPLICATES
            and 0 <= stats['saturated'] <= n, 'Position counts')
    bands = stats['distribution']
    require(set(bands) == {'unused', 'rare', 'moderate', 'common', 'majority'}
            and sum(b['atoms'] for b in bands.values()) == ATOMS
            and sum(b['postings'] for b in bands.values()) == total, 'DF bands')
    a, b = stats['support_drift'], stats['amplitude_drift']
    require(min(a, b) >= 0 and a + b <= DUPLICATES
            and stats['needs_review'] is bool(a + b), 'Drift')
    return 'review_drift' if a + b else 'documents_verified'


def terminal(root, run, package, pins, receipt, exit_pin):
    """Verify the supervisor and child independently, under the reader's locks."""
    available(root, run, pins)
    budget, wall, gib = limits(run)
    out = root / 'results' / run
    log = root / 'logs' / (run + '.log')
    expected = {'lock.json', 'receipt.json', 'done.json'}
    if run.startswith('tx'):
        expected.add('prior.npz')
    require({p.name for p in out.iterdir()} == expected, 'Output inventory')
    lock = raw(out / 'lock.json')
    doc = raw(out / 'receipt.json')
    end = raw(log.with_suffix('.exit.json'))
    require(sha(encode(corpus.files(root / 'code' / run))) == package
            and sha(doc) == receipt and sha(end) == exit_pin
            and raw(out / 'done.json') == encode(dict(sha256=receipt)) + b'\n', 'Receipt')
    start, info, status = map(json.loads, (lock, doc, end))
    data = raw(log)
    lines = data.splitlines()
    header = dict(run=run, package=package, supervisor=start['supervisor'], cpu=start['cpu'],
                  start=status['start'], pins=pins)
    require(lines[0] == encode(header) and status['code'] == 0 and status['cause'] is None
            and status['log_sha256'] == sha(data) and status['pid'] == start['pid']
            and all(status[k] == v for k, v in header.items())
            and lines[-2:] == [f'Done {run} {receipt}'.encode(), b'Exit 0'], 'Supervisor')
    require(all(start[k] == v for k, v in header.items() if k != 'start')
            and all(info[k] == v for k, v in start.items())
            and start['offline'] is True and info['lock'] == sha(lock)
            and info['tests'] == TESTS and info['peak_cuda'] == 0, 'Worker')
    require(status['start'] <= start['start'] < status['end']
            and 0 < status['end'] - status['start'] < wall
            and 0 < info['elapsed'] < wall and 0 < info['cpu_seconds'] < budget
            and 0 < info['peak_kib'] < gib * 2 ** 20, 'Limits')
    return info['result']


def bridge(root, package, pins):
    run, receipt, exit_pin, projection = pins[2:]
    info = terminal(root, run, package, pins[:2], receipt, exit_pin)
    require(info == dict(documents=1280, projection=projection), 'Custodian')
    blob = raw(root / 'results' / run / 'prior.npz')
    corpus.projection(blob, projection)
    return blob


def verified(root, run, package, pins, receipt, exit_pin):
    """No bool pass-through for review_drift; the caller must handle the refusal."""
    require(run.startswith('ty'), 'Replay only')
    result = terminal(root, run, package, pins, receipt, exit_pin)
    full = parents(root, pins)
    bridge(root, package, pins)
    report = result['audit']
    require(decision(report, full, pins) == result['decision'] == 'documents_verified',
            'Review drift')
    return report
