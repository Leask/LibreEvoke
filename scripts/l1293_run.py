"""Restore both original lexical reference distributions for frozen probe moves."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l14_data import raw
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1211_run import BASE, PARENT, ROSTER, SHA, load
from l1216_run import data
from l1264_run import INPUTS as PRIOR, SOURCE, inputs
from l1292_run import checked
from l1293_pairhybrid import ARMS, FIELDS, PILOT, evaluate, lexical, semantic, summarize

MIX = Path('../lexreplay-v1264')
LAST = Path('../rolerank-v1292')
INPUTS = {
    **PRIOR, BASE.name: PARENT, ROSTER.name: SHA,
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    MIX.name: '1243bafb9ce57c08c8d8170ab793f11e6cf121292d7ec41bc9fe4b636ab0afa5',
    LAST.name: 'f7ac8a3fa58e31d99fb31ef33150ccc24e610b08ebd9457ceb79bdde881c6daf',
}


def config():
    files = ['l1-293-pairhybrid.md', 'l1293_run.py', 'l1293_pairhybrid.py', 'test_l1293.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=[*ARMS, 'fair'], fields=list(FIELDS), pilot=PILOT)


def run(small):
    paths = raw('examples'), raw('products')
    rows = data(PILOT if small else None)[0]
    slates = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    old = json.loads((LAST / 'results/fit.json').read_text())['scores']['history']
    prefix, history, hashes = {}, {}, {}
    for loc, d in rows.items():
        qs, titles, target, labels, _ = load(loc, paths, small)
        check(np.array_equal(target, d['target']) and np.array_equal(labels, d['labels']), 'Probe order')
        with checked(LAST, loc) as frozen:
            s, signs = semantic(d, frozen)
        if not small:
            base = next(r for r in old.values() if r['destination'] == loc)['learned']
            pure = summarize(s)
            for k in (*ARMS, 'fair'):
                for field in FIELDS[:3]:
                    check(pure[k][field] == base[k][field], 'Original totals')
        parts = list(inputs(loc, slates, 2048, paths))
        prompts = [q for p in parts for q in p[0]]
        docs = [t for p in parts for t in p[1]]
        lengths = np.concatenate([p[2] for p in parts])
        with checked(MIX, loc) as f:
            scale = f['scale']
            lex = lexical(prompts, docs, lengths, f['lex'], qs, titles)
        pilot = [s[:2 * PILOT], lex[:, :2 * PILOT], signs[:2 * PILOT], scale]
        prefix[loc] = sha256(b''.join(t.tobytes() for t in pilot)).hexdigest()
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Prefix')
        for record in evaluate(s, signs, lex, scale):
            history[str(len(history))] = dict(site=loc, **record)
            print(loc, record['channel'], record['side'], record['learned']['dd'], flush=True)
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, lexical=lex, semantic=s, signs=signs, scale=scale)
            hashes[loc] = digest(path)
    passed = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.293 Paired hybrid', 'pairhybrid', (*ARMS, 'fair'), FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for arm in arms:
                for field in fields:
                    key = arm + '_' + field
                    value = record['learned'][arm][field]
                    expected.setdefault(series + '-' + key, []).append(value)
                    task.get_logger().report_scalar(series, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
