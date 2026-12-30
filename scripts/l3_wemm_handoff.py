"""Independent WeMM pilot cost review and single, separately pinned ti start."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys


PARENT = '5ef7272558b976a350cdeb00e162627fbfb1e5f7b63cafd6be61f95d94ff9550'
READER = 'a896ae99368cd4d3a4df905d3f43c1ce881e9626016b95c6cabe87aad7b469e3'
FIRST = '35ee7966e9ccca004e466c13a2fe8992a0c67243891d8faaf40ef6b8c51b5af9'
HERE = Path(__file__).resolve().parent


def helpers():
    path = HERE / 'l3_stage_pilot.py'
    if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != PARENT:
        raise ValueError('Pilot helper')
    spec = importlib.util.spec_from_file_location('l3_stage_pilot', path)
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    return pilot.load(HERE / 'l3_stage_wait.py'), pilot


def package(stage, folder, expected):
    stage.check(folder.is_dir() and folder.resolve() == folder, 'Code folder')
    pins = {p.name: stage.digest(p) for p in folder.iterdir()}
    stage.check(hashlib.sha256(stage.encode(pins)).hexdigest() == expected, 'Bundle')


def parents(stage, pilot, root, proof):
    """Authenticate both outer launches as well as their independent waits."""
    stage.check(len(proof) == 10, 'Parent witnesses')
    mapping = proof[:5]
    name, _, status, wait, launch = proof[5:]
    stage.check(re.fullmatch('th35[0-9]{2}', name) and all(
        re.fullmatch('[0-9a-f]{64}', pin) for pin in proof[6:]), 'Pilot pins')
    stage.arguments(name, mapping)
    paths = stage.layout(root, name)
    data = stage.read(root / 'logs' / (name + '.launch.json'), launch)
    claim = json.loads(data)
    end = stage.waited(root, name, status, wait)
    stage.check(type(claim['cpu']) is int and type(claim['owner']) is int
                and claim['owner'] > 0 and claim['cpu'] == end['cpu']
                and data == stage.encode(dict(run=name, package=stage.DENSE, helper=PARENT,
                        approvals=mapping, cpu=end['cpu'], owner=claim['owner'])) + b'\n',
                'Pilot launch')
    _, owners = pilot.lineage(stage, root, name, mapping)
    return paths, owners


def evaluate(stage, root, run, cpu, proof):
    from l3_wemm_cost import ROWS, reviewed
    from l3_wemm_first import LIMIT, PILOT, claim_path, fixed

    stage.check(PILOT == stage.DENSE, 'Pilot bundle')
    inventory, pilot = proof[:3], proof[5:8]
    waits = [proof[3], proof[8]]
    ref, cost = reviewed(root, PILOT, inventory, pilot, waits)
    stage.check(cost['authorized'] is False and cost['work']['first_rows'] == ROWS == 8192
                and cost['first_request'] == [ref.anchor, 0, 18], 'First request')
    claim = claim_path(root, ref)
    plan = dict(run=run, cpu=cpu, package=FIRST, inventory=inventory, pilot=pilot,
                waits=waits, review=fixed(cost))
    binding = dict(plan=plan, parents=proof, helper=stage.digest(Path(__file__).resolve()))
    pin = hashlib.sha256(stage.encode(binding)).hexdigest()
    feasible = (cost['payload_floor_met'] and not os.path.lexists(claim)
                and cost['compute']['first_review_compute_s'] < LIMIT)
    return dict(cost=cost, binding=binding, decision=pin if feasible else None), claim


def before_start(stage, root, plan, cost):
    import l3_wemm_job as job

    free, ram = job.available(plan)
    stage.check(free >= cost['work']['free_floor_plus_payload']
                and ram >= 32 * job.GIB, 'First resources')
    job.offline()
    job.idle()
    stage.idle()


def admit(stage, pilot, root, run, cpu, proof, approved=None):
    """Caller owns both locks. Only an explicit start can create any file."""
    stage.check(re.fullmatch('ti35[0-9]{2}', run), 'First run')
    stage.check(type(cpu) is int and cpu in os.sched_getaffinity(0), 'CPU')
    stage.check(approved is None or re.fullmatch('[0-9a-f]{64}', approved), 'Decision pin')
    logs = root / 'logs'
    stage.check(all(p.is_dir() and p.resolve() == p for p in (
        root, logs, root / 'tmp', root / 'results')), 'Workspace')
    reserved = [logs / (run + ext) for ext in (
        '.plan.json', '.launch.json', '.exit.json', '.wait.json', '.log')]
    reserved.extend([root / 'results' / run, root / 'tmp' / run])

    def active(owners=()):
        stage.check(not any(os.path.lexists(p) for p in reserved), 'Prior attempt')
        for key in ('d8802', 'd8803', 'd8804'):
            stop = root.parent / 'L2' / 'logs' / (key + '.stop')
            stage.check(not os.path.lexists(stop), 'Stopped')
        for key in ('supply', 'L3', 'g3001', 'j3002', 'td3301', 'te3301', 'f3001', 'tf3001',
                    'ta3103', 'tb3101', run, *owners):
            stage.check(not os.path.lexists(logs / (key + '.stop')), 'Stopped')

    active()
    paths, owners = parents(stage, pilot, root, proof)
    if approved is None:
        folder, expected = HERE / 'reader', READER
    else:
        folder, expected = root / 'code' / run, FIRST
        paths = paths[1:]  # The 36-file producer already contains the entire pilot.
    package(stage, folder, expected)
    paths = [str(folder), *paths]
    original = sys.path[:]
    try:
        sys.path[:0] = paths
        report, claim = evaluate(stage, root, run, cpu, proof)
        if approved is None:
            active((*owners, proof[0], proof[5]))
            return report
        stage.check(approved == report['decision'], 'Unapproved first segment')
        binding = report['binding']
        plan = binding['plan']
        before_start(stage, root, plan, report['cost'])
        active((*owners, proof[0], proof[5]))
        package(stage, folder, FIRST)
        stage.check(not os.path.lexists(claim), 'Prior first attempt')
        pin = stage.save(reserved[0], plan)
        import l3_wemm_first as first

        stage.check(first.plan(root, run, pin) == plan, 'Plan drift')
        mark = stage.save(reserved[1], dict(binding, decision=approved,
                          plan_sha256=pin, owner=os.getpid()))
        return paths, pin, mark
    finally:
        sys.path[:] = original


def execute(stage, pilot, root, run, cpu, proof, approved=None):
    with stage.review(root):
        result = admit(stage, pilot, root, run, cpu, proof, approved)
        if approved is None:
            return result
        paths, pin, mark = result

    python = root.parent / 'L1/L1-venv/bin/python'
    cmd = [str(python), '-B', '-s', '-P', '-u',
           str(root / 'code' / run / 'l3_wemm_job.py'), 'start', run, pin]
    proc = subprocess.Popen(cmd, cwd=root, env=stage.environment(paths),
                            stdin=subprocess.DEVNULL)
    return dict(stage.observe(root, run, proc), plan_sha256=pin, launch_sha256=mark)


if __name__ == '__main__':
    os.umask(0o077)
    base = Path.home() / 'Working/LibEvoke/L3'
    fingerprint, mode, name, core, *args = sys.argv[1:]
    if not (sys.flags.isolated and sys.dont_write_bytecode
            and Path(sys.executable) == base.parent / 'L1/L1-venv/bin/python'
            and Path(__file__).resolve() == Path(__file__)
            and hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == fingerprint):
        raise ValueError('Isolated parent')
    waiter, guardian = helpers()
    waiter.check((mode == 'review' and len(args) == 10)
                 or (mode == 'start' and len(args) == 11), 'Arguments')
    clean = waiter.environment([])
    os.environ.clear()
    os.environ.update(clean)
    cpu = int(core)
    waiter.check(cpu in os.sched_getaffinity(0), 'CPU')
    os.sched_setaffinity(0, {cpu})
    if mode == 'review':
        os.nice(15)
    result = execute(waiter, guardian, base, name, cpu, args[:10], *args[10:])
    print(waiter.encode(result).decode(), flush=True)
