"""External evidence required between mapping, sampling and any extension."""

import json
import os
import re

from l3_dense_inventory import WIDTH, WITNESSES, audit, contract, restore, samples
from l3_dense_pilot import audit as audit_vectors, read
from l3_dense_teacher import PINS, REVISION, TOKENIZER, VERSIONS, verify_probe
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_guard import GIB, digest


PARENTS = {
    'f3001': 'f5b7fe5d423eea90f3d3d688f6f8e7b09f56c05c4f0ba8e2e78da3f58132ad8a',
    'd8803': '563a539dbcf20e2642b1932e0e4da713beb9db98f0a82663b7e74855528d8894',
}
# Each producer runs the same synthetic suite before consuming real inputs.
TESTS = 36


def limits(run):
    require(re.fullmatch(r't[gh]35[0-9]{2}', run), 'Run identity')
    return (900, 1200, 6) if run.startswith('tg') else (7200, 7200, 32)


def sources(root):
    for name, pin in PARENTS.items():
        parent = root if name == 'f3001' else root.parent / 'L2'
        require(package(parent / 'code' / name) == pin, 'Parent source')


def package(path):
    require(path.is_dir() and path.resolve() == path, 'Code folder')
    return sha(encode({f.name: digest(f) for f in path.iterdir()}))


def terminal(root, run, pin, receipt, exit_pin):
    """All three digests must come from outside the producer directory."""
    cpu, wall, rss = limits(run)
    folder = root / 'results' / run
    logs = root / 'logs'
    require(not any(os.path.lexists(p) for p in (folder / 'failure.json',
                logs / (run + '.stop'))), 'Stopped producer')
    lock = read(folder / 'lock.json')
    data = read(folder / 'receipt.json')
    status = read(logs / (run + '.exit.json'))
    require(sha(data) == receipt and sha(status) == exit_pin
            and read(folder / 'done.json') == encode(dict(sha256=receipt)) + b'\n',
            'Terminal pin')
    doc, end = json.loads(data), json.loads(status)
    log = read(logs / (run + '.log'))
    lines = log.splitlines()
    header = json.loads(lines[0])
    require(end['code'] == 0 and end['cause'] is None and sha(log) == end['log_sha256']
            and end['run'] == run and end['package'] == pin and end['pid'] == doc['pid']
            and end['supervisor'] == doc['supervisor'] and end['cpu'] == doc['cpu']
            and header == {k: end[k] for k in ('run', 'package', 'cpu', 'supervisor', 'start')}
            and lines[-2:] == [f'Done {run} {receipt}'.encode(), b'Exit 0'], 'Supervisor')
    require(end['start'] <= doc['start'] < end['end']
            and 0 < end['end'] - end['start'] < wall
            and 0 < doc['elapsed'] < wall and 0 < doc['cpu_seconds'] < cpu
            and 0 < doc['peak_kib'] < rss * 2 ** 20, 'Producer limits')
    require(doc['run'] == run and doc['package'] == pin == package(root / 'code' / run)
            and doc['tests'] == TESTS > 0 and doc['parents'] == PARENTS
            and doc['offline'] is True and doc['lock'] == sha(lock)
            and json.loads(lock) == {k: doc[k] for k in (
                'run', 'package', 'cpu', 'supervisor', 'pid', 'start', 'offline',
                'parents', 'inventory')}, 'Provenance')
    names = {'lock.json', 'receipt.json', 'done.json'}
    names.add('mapping.npz' if run.startswith('tg') else 'vectors')
    require({p.name for p in folder.iterdir()} == names, 'Result set')
    return doc


def mapping(root, pin, args):
    from l3_visibility_run import records

    name, receipt, exit_pin = args
    require(name.startswith('tg'), 'Mapping job')
    doc = terminal(root, name, pin, receipt, exit_pin)
    files = [root / 'results' / x / 'receipt.json' for x in ('u3001', 'e3001')]
    spec = contract(*(read(p) for p in files))
    result = doc['result']
    path = root / 'results' / name / 'mapping.npz'
    require(doc['inventory'] == [] and doc['peak_cuda'] == 0
            and result['source'] == spec._asdict() and result['prefix'] == WIDTH
            and result['witnesses'] == list(WITNESSES)
            and result['starts'] == samples(spec.unique)
            and result['vectors_bytes'] == spec.unique * 4096 * 4
            and result['file'] == digest(path), 'Mapping identity')
    plan = restore(path, spec, result['mapping'])
    source = root / 'cache/t2' / spec.digest
    require(source.stat().st_size == spec.size, 'Collection size')
    rows = records(source, 0, spec.rows, spec.digest, spec.order)
    require(audit(plan, rows, spec) == result['sequence'], 'Mapping sequence')
    return source, plan


def accept(root, pin, args, pilot):
    """No model imports or forwards. Run inside new consumer locks."""
    name, receipt, exit_pin = pilot
    require(name.startswith('th'), 'Pilot job')
    sources(root)
    doc = terminal(root, name, pin, receipt, exit_pin)
    require(doc['inventory'] == list(args) and 0 < doc['peak_cuda'] <= 22 * GIB, 'Parent')
    meta = doc['result']['teacher']
    verify_probe(meta['probe'])
    require(meta['versions'] == VERSIONS and meta['sources'] == PINS
            and meta['tokenizer'] == TOKENIZER and meta['revision'] == REVISION
            and meta['seed'] == 27001 and meta['tf32'] is False
            and meta['batch'] == 4 and meta['role'] == 'document'
            and len(bytes.fromhex(meta['warmup'])) == 32, 'Teacher')
    source, plan = mapping(root, pin, args)
    rest = audit_vectors(root / 'results' / name / 'vectors', source, plan,
                         doc['result']['pilot'])
    terminal(root, args[0], pin, args[1], args[2])
    terminal(root, name, pin, receipt, exit_pin)
    sources(root)
    return rest
