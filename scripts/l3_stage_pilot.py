"""Revalidate tx/ty at the th GPU boundary. Not part of a worker package."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


WAITER = '06acc2724d81f408c87867f34f5b645c3198350605adab08d26c943f66758318'


def load(path):
    if not (path.is_file() and path.resolve() == path
            and hashlib.sha256(path.read_bytes()).hexdigest() == WAITER):
        raise ValueError('Waiter identity')
    spec = importlib.util.spec_from_file_location('l3_stage_wait', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lineage(stage, root, run, proof):
    """Call under both review locks, using only the pinned tg launch."""
    stage.check(run.startswith('th'), 'Pilot only')
    stage.arguments(run, proof)
    name, _, exit_pin, mark, launch = proof
    data = stage.read(root / 'logs' / (name + '.launch.json'), launch)
    claim = json.loads(data)
    end = stage.waited(root, name, exit_pin, mark)
    approvals = claim['approvals']
    stage.check(type(approvals) is list and type(claim['cpu']) is int
                and type(claim['owner']) is int and claim['owner'] > 0
                and claim['cpu'] == end['cpu'] and claim['helper'] == WAITER
                and claim['run'] == name and claim['package'] == stage.DENSE
                and data == stage.encode(claim) + b'\n', 'Mapping launch')
    stage.arguments(name, approvals)
    replay, _, status, _, witness, _ = approvals
    checked = stage.waited(root, replay, status, witness)
    stage.check(checked['end'] <= end['start'], 'Mapping overlap')

    original = sys.path[:]
    try:
        # Validate both package trees before importing any frozen validator.
        mapping = stage.layout(root, name)
        sys.path[:0] = stage.layout(root, replay)
        stage.admit(root, name, approvals)
        sys.path[:] = mapping + original
        return stage.admit(root, run, proof), (replay, checked['pins'][2])
    finally:
        sys.path[:] = original


def launch(stage, root, run, cpu, proof):
    stage.check(run.startswith('th'), 'Pilot only')
    stage.arguments(run, proof)
    stage.check(type(cpu) is int and cpu in os.sched_getaffinity(0), 'CPU')
    logs = root / 'logs'
    stage.check(all(p.is_dir() and p.resolve() == p for p in (
        root, logs, root / 'tmp', root / 'results')), 'Workspace')

    def active(owners=()):
        for key in ('supply', 'L3', 'te3301', 'td3301', 'f3001', 'tf3001',
                    'ta3103', 'tb3101', *owners, proof[0], run):
            stage.check(not os.path.lexists(logs / (key + '.stop')), 'Stopped')

    with stage.review(root):
        active()
        paths = stage.layout(root, run)
        tail, owners = lineage(stage, root, run, proof)
        reserved = [logs / (run + ext) for ext in ('.exit.json', '.wait.json', '.log')]
        reserved.extend([root / 'results' / run, root / 'tmp' / run])
        stage.check(not any(os.path.lexists(p) for p in reserved), 'Prior attempt')
        stage.idle()
        active(owners)
        claim = dict(run=run, cpu=cpu, package=stage.DENSE, approvals=proof,
                     owner=os.getpid(), helper=stage.digest(Path(__file__).resolve()))
        mark = stage.save(logs / (run + '.launch.json'), claim)

    python = root.parent / 'L1/L1-venv/bin/python'
    cmd = [str(python), '-B', '-s', '-P', '-u',
           str(root / 'code' / run / 'l3_dense_job.py'),
           'start', run, stage.DENSE, str(cpu), *tail]
    proc = subprocess.Popen(cmd, cwd=root, env=stage.environment(paths),
                            stdin=subprocess.DEVNULL)
    return dict(stage.observe(root, run, proc), launch_sha256=mark)


if __name__ == '__main__':
    os.umask(0o077)
    base = Path.home() / 'Working/LibEvoke/L3'
    fingerprint, name, core, *proof = sys.argv[1:]
    script = Path(__file__)
    if not (sys.flags.isolated and sys.dont_write_bytecode
            and Path(sys.executable) == base.parent / 'L1/L1-venv/bin/python'
            and script.resolve() == script
            and hashlib.sha256(script.read_bytes()).hexdigest() == fingerprint):
        raise ValueError('Isolated parent')
    waiter = load(script.with_name('l3_stage_wait.py'))
    clean = waiter.environment([])
    os.environ.clear()
    os.environ.update(clean)
    print(waiter.encode(launch(waiter, base, name, int(core), proof)).decode(), flush=True)
