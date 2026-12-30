"""Review, launch or verify one tj successor outside the frozen Rio packages."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
HANDOFF = '00578085568b627b0d7561a06608ff885069acd9f39497afe64717010868b694'
VALIDATOR = '744b0aa5b1cb6a67ea743eff6bd5d2ade9c690644e9cf4e6ecb2e0b9a548320c'
SUCCESSOR = '1eb76e24fb5ef7439553e130586bf4d36158e535822171e775e5043f77e1073c'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def module(name, expected):
    path = HERE / (name + '.py')
    if not (path.resolve() == path and path.is_file() and sha(path.read_bytes()) == expected):
        raise ValueError('Helper identity')
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def approved(stage, raw, pin):
    stage.check(len(raw) <= 65536 and sha(raw) == pin, 'Review pin')
    ticket = json.loads(raw)
    stage.check(raw == stage.encode(ticket) + b'\n'
                and set(ticket) == {'helper', 'launch', 'plan'}
                and stage.digest(Path(__file__).resolve()) == ticket['helper'],
                'Review shape')
    return ticket


def ancestry(gate, stage, pilot, root, prior, launch):
    stage.check(type(prior) is list and len(prior) == 5, 'First identity')
    name, pin, _, status, wait = prior
    stage.check(re.fullmatch('ti35[0-9]{2}', name) and all(
        re.fullmatch('[0-9a-f]{64}', k) for k in [*prior[1:], launch]), 'First pins')
    logs = root / 'logs'
    raw = stage.read(logs / (name + '.launch.json'), launch)
    doc = json.loads(raw)
    plan = doc['plan']
    parents = doc['parents']
    binding = dict(plan=plan, parents=parents, helper=HANDOFF)
    data = stage.read(logs / (name + '.plan.json'), pin)
    stage.check(type(doc['owner']) is int and doc['owner'] > 0
                and raw == stage.encode(dict(binding, decision=sha(stage.encode(binding)),
                                             plan_sha256=pin, owner=doc['owner'])) + b'\n'
                and data == stage.encode(plan) + b'\n' and plan['run'] == name
                and plan['package'] == gate.FIRST and type(parents) is list and len(parents) == 10
                and plan['inventory'] == parents[:3] and plan['pilot'] == parents[5:8]
                and plan['waits'] == [parents[3], parents[8]], 'First launch')
    stage.waited(root, name, status, wait)
    paths, owners = gate.parents(stage, pilot, root, parents)
    folder = root / 'code' / name
    gate.package(stage, folder, gate.FIRST)
    return [str(folder), *paths[1:]], (*owners, parents[0], parents[5], name)


@contextmanager
def imports(paths):
    old = sys.path[:]
    try:
        sys.path[:0] = paths
        yield
    finally:
        sys.path[:] = old


def guard_for(stage, root, names, reserved):
    def guard():
        for stub in ('d8802', 'd8803', 'd8804'):
            stop = root.parent / 'L2/logs' / (stub + '.stop')
            stage.check(not os.path.lexists(stop), 'Stopped')
        for stub in ('supply', 'L3', 'g3001', 'j3002', 'td3301', 'te3301', 'f3001',
                     'tf3001', 'ta3103', 'tb3101', *names):
            stage.check(not os.path.lexists(root / 'logs' / (stub + '.stop')), 'Stopped')
        stage.check(not any(os.path.lexists(p) for p in reserved), 'Prior attempt')
    return guard


def claim_path(stage, follow, root, plan):
    # Use the producer's key, not run or wall time, to spot a renamed retry.
    parent, result, status = follow.previous(root, plan['prior'])
    stage.check(set(plan) == {'run', 'cpu', 'package', 'prior', 'audit', 'reviewed',
                              'inventory', 'pilot', 'budget'}
                and all(plan[k] == parent[k] for k in ('inventory', 'pilot')), 'Parent fields')
    checked = follow.seconds(plan['reviewed'])
    stage.check(checked <= time.time() and follow.seconds(plan['audit']['audit_s'])
                <= checked - follow.seconds(status['end']), 'Review time')
    name, receipt, _ = parent['inventory']
    evidence = stage.read(root / 'results' / name / 'receipt.json', receipt)
    spec = SimpleNamespace(**json.loads(evidence)['result']['source'])
    ref = SimpleNamespace(spec=spec, teacher=result['output']['teacher'])
    return follow.stamp(root, ref, plan['budget']['request'][1])


def launch_record(ticket, pin, mark, pid):
    return dict(approval=pin, plan_sha256=mark, owner=pid, helper=ticket['helper'],
                run=ticket['plan']['run'], first_launch=ticket['launch'])


def audit(stage, follow, root, ticket, pin, witnesses, guard):
    plan = ticket['plan']
    run = plan['run']
    mark, receipt, status, wait, launch = witnesses
    stage.check(mark == sha(stage.encode(plan) + b'\n'), 'Different approved plan')
    raw = stage.read(root / 'logs' / (run + '.launch.json'), launch)
    owner = json.loads(raw)['owner']
    stage.check(type(owner) is int and owner > 0 and
                raw == stage.encode(launch_record(ticket, pin, mark, owner)) + b'\n',
                'Successor launch')
    stage.waited(root, run, status, wait)
    _, report = follow.audit(root, run, mark, [receipt, status, wait], guard)
    guard()
    stage.check(report['authorized'] is False, 'No further launch')
    return dict(approval=pin, witnesses=witnesses, audit=report)


def execute(gate, stage, pilot, root, cpu, mode, args, raw=None):
    """Exactly one operation. The external custodian retains the proposal."""
    stage.check(type(cpu) is int and cpu in os.sched_getaffinity(0), 'CPU')
    stage.check(mode in ('review', 'start', 'audit'), 'Operation')
    if mode == 'review':
        run, *prior, launch = args
        stage.check(raw is None and len(prior) == 5, 'Review inputs')
    else:
        pin, *witnesses = args
        stage.check(len(witnesses) == (5 if mode == 'audit' else 0), 'Witness count')
        ticket = approved(stage, raw, pin)
        plan = ticket['plan']
        run, prior, launch = plan['run'], plan['prior'], ticket['launch']
        stage.check(plan['package'] == SUCCESSOR and type(plan['cpu']) is int and
                    (mode == 'audit' or cpu == plan['cpu']), 'Approved execution')
    stage.check(re.fullmatch('tj35[0-9]{2}', run), 'Successor run')
    logs = root / 'logs'
    stage.check(all(p.is_dir() and p.resolve() == p for p in (
        root, logs, root / 'tmp', root / 'results')), 'Workspace')
    reserved = [logs / (run + ext) for ext in (
        '.plan.json', '.launch.json', '.exit.json', '.wait.json', '.log')]
    reserved.extend([root / 'results' / run, root / 'tmp' / run])
    folder = root / 'code' / run
    with stage.review(root):
        veto = [] if mode == 'audit' else reserved
        guard_for(stage, root, (run,), veto)()
        paths, owners = ancestry(gate, stage, pilot, root, prior, launch)
        guard = guard_for(stage, root, (run, *owners), veto)
        guard()
        if mode != 'review':
            gate.package(stage, folder, SUCCESSOR)
            paths[0] = str(folder)
        with imports(paths):
            if mode == 'review':
                follow = module('l3_wemm_successor', VALIDATOR)
                proposal = follow.proposal(root, prior, guard)
                plan = dict(proposal, run=run, cpu=cpu, package=SUCCESSOR)
                guard()
                stage.check(not os.path.lexists(claim_path(stage, follow, root, plan)),
                            'Prior claim')
                return dict(plan=plan, launch=launch, helper=stage.digest(Path(__file__).resolve()))

            import l3_wemm_successor as follow

            if mode == 'audit':
                return audit(stage, follow, root, ticket, pin, witnesses, guard)

            claim = claim_path(stage, follow, root, plan)
            stage.check(not os.path.lexists(claim), 'Prior claim')
            ref, _, _ = follow.reopen(root, plan, guard)
            stage.check(claim == follow.stamp(root, ref, 18), 'Successor key')
            gate.before_start(stage, root, plan, dict(work=dict(
                free_floor_plus_payload=plan['budget']['floor'])))
            gate.package(stage, folder, SUCCESSOR)
            guard()
            stage.check(not os.path.lexists(claim), 'Prior claim')
            mark = stage.save(reserved[0], plan)
            stage.check(follow.plan(root, run, mark) == plan, 'Plan drift')
            begun = stage.save(reserved[1], launch_record(ticket, pin, mark, os.getpid()))

    cmd = [str(root.parent / 'L1/L1-venv/bin/python'), '-B', '-s', '-P', '-u',
           str(folder / 'l3_wemm_follow.py'), 'start', run, mark]
    proc = subprocess.Popen(cmd, cwd=root, env=stage.environment(paths), stdin=subprocess.DEVNULL)
    return dict(stage.observe(root, run, proc), launch_sha256=begun, plan_sha256=mark)


if __name__ == '__main__':
    os.umask(0o077)
    base = Path.home() / 'Working/LibEvoke/L3'
    fingerprint, action, core, *tail = sys.argv[1:]
    if not (sys.flags.isolated and sys.dont_write_bytecode
            and Path(sys.executable) == base.parent / 'L1/L1-venv/bin/python'
            and Path(__file__).resolve() == Path(__file__)
            and sha(Path(__file__).read_bytes()) == fingerprint):
        raise ValueError('Isolated parent')
    handoff = module('l3_wemm_handoff', HANDOFF)
    waiter, guardian = handoff.helpers()
    waiter.check(len(tail) == {'review': 7, 'start': 1, 'audit': 6}.get(action), 'Arguments')
    clean = waiter.environment([])
    os.environ.clear()
    os.environ.update(clean)
    cpu = int(core)
    waiter.check(cpu in os.sched_getaffinity(0), 'CPU')
    os.sched_setaffinity(0, {cpu})
    if action != 'start':
        os.nice(15)
    data = None if action == 'review' else sys.stdin.buffer.read(65537)
    result = execute(handoff, waiter, guardian, base, cpu, action, tail, data)
    print(waiter.encode(result).decode(), flush=True)
