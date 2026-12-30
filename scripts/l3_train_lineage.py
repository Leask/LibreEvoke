"""Immutable block ownership for the L3.3 interrupted document stream."""

import json
import os

from l3_lex_verify import raw
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_corpus import BLOCK, TOTAL
from l3_train_terminal import LOCKS, PILOT, PILOT_EXIT, files, terminal


RUN = 'te3302'
OLD = 'te3301'
FIRST = 'td3301'
CUT = 760
STARTS = range(0, TOTAL, BLOCK)
EVIDENCE = '68cb210055c24111a2c08744bbcf41035a5d0174e81e9285b73a5882f0772625'
CHARGED = 52000
LIMIT = 75600


def owner(index):
    require(type(index) is int and 0 <= index < len(STARTS), 'Block index')
    if not index:
        return FIRST
    return OLD if index < CUT else RUN


def witness(root):
    data = raw(root / 'code' / RUN / 'l3-3-interrupted.json')
    require(sha(data) == EVIDENCE, 'Interrupted evidence')
    doc = json.loads(data)
    marks = doc['ordered_sidecar_sha256']
    seen, earlier = doc['observed'], doc['te3301_before_reboot']
    require(doc['rows'] == TOTAL and doc['block_rows'] == BLOCK
            and doc['first_unprocessed_row'] == seen['stats']['count'] == STARTS[CUT]
            and doc['remaining_blocks'] == len(STARTS) - CUT
            and len(marks) == doc['prefix_blocks'] == CUT
            and earlier['sidecars'] == 755 and marks[0] == seen['td']
            and sha(encode(marks[1:756])) == earlier['sha256']
            and marks[-4:] == seen['last4']
            and sha(encode(marks[1:])) == seen['te']
            and sha(encode(marks)) == seen['all'], 'Interrupted stream')
    return seen, marks


def inventory(folder, starts, terminal_files=()):
    expected = {'lock.json', *terminal_files}
    expected.update(f'rows-{s:07d}.{ext}' for s in starts for ext in ('npz', 'json'))
    require(folder.resolve() == folder and folder.is_dir()
            and {p.name for p in folder.iterdir()} == expected, 'Owner inventory')
    for p in folder.iterdir():
        require(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1,
                'Non-private block')


def interrupted(root, seen):
    folder = root / 'results' / OLD
    logs = root / 'logs'
    inventory(folder, STARTS[1:CUT])
    require({p.name for p in logs.glob(OLD + '.*')} == {OLD + '.log'},
            'Interrupted log inventory')
    locked = raw(folder / 'lock.json')
    log = raw(logs / (OLD + '.log'))
    require(sha(locked) == seen['lock'] == LOCKS[OLD] and sha(log) == seen['log']
            and len(log) == seen['log_bytes'], 'Interrupted lock or log')
    lock, header = json.loads(locked), json.loads(log.splitlines()[0])
    code = files(root / 'code' / OLD)
    require(lock['run'] == header['run'] == OLD and lock['pid'] == 311323
            and code == lock['code'] and lock['package'] == header['package']
            == seen['package'] == sha(encode(code)), 'Interrupted package')
    for name, pin in lock['parent_packages'].items():
        require(sha(encode(files(root / 'code' / name))) == pin, 'Parent code')
    require(set(lock['parent_packages']) == {'f3001', 'tf3001'}, 'Parents')
    new = files(root / 'code' / RUN)
    require(all(new.get(k) == v for k, v in code.items()), 'Changed base')
    pilot_end = json.loads(raw(logs / (FIRST + '.exit.json')))
    require(pilot_end['end'] <= header['start'] <= lock['start'] < 1798586931
            and pilot_end['end'] - pilot_end['start'] + 1798586931 - header['start']
            < CHARGED and CHARGED + LIMIT < 36 * 3600, 'Cumulative budget')


def ancestry(root):
    seen, marks = witness(root)
    for name in (FIRST, OLD, RUN, 'ta3103', 'tb3101', 'L3', 'supply'):
        require(not os.path.lexists(root / 'logs' / (name + '.stop')), 'Stopped')
    pilot = terminal(root, FIRST, PILOT, PILOT_EXIT)
    inventory(root / 'results' / FIRST, STARTS[:1], ('receipt.json', 'done.json'))
    require(pilot['projected_hours'] < 36 and pilot['projected_bytes'] < 3 * 2 ** 30
            and sha(encode(pilot['shard']) + b'\n') == marks[0], 'Pilot')
    interrupted(root, seen)
    return seen, marks


def check_prefix(parts, marks, seen):
    require(len(parts) == len(marks) == CUT
            and all(s['start'] == i * BLOCK and s['count'] == BLOCK
                    and sha(encode(s) + b'\n') == marks[i] for i, s in enumerate(parts))
            and all(sum(s[k] for s in parts) == v for k, v in seen['stats'].items()),
            'Prefix reconciliation')
