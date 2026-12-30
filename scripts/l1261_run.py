"""Replay the original GPU batches, intervening only on query tokens."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import raw
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l1211_run import ROSTER, SHA as PROBE_SHA
from l1212_run import SOURCE as PROBES, SHA as PROBE_CODES
from l1245_run import SOURCE as SLATES, SHA as SLATE_SHA
from l1246_run import LISTS, INPUTS as PRIOR
from l1261_tokendrop import FIELDS, MID, PILOT, chunk, combine, summary

PREVIOUS = Path('../decisionreach-v1260')
INPUTS = {
    ROSTER.name: PROBE_SHA, PROBES.name: PROBE_CODES,
    SLATES.name: SLATE_SHA, LISTS.name: PRIOR[LISTS.name],
    PREVIOUS.name: '28237c4f1eb1f71bb633c79f462cb3dad1828df1c5e5fc9c68d63819a6a9decf',
}


def config():
    files = ['l1-261-tokendrop.md', 'l1261_run.py', 'l1261_tokendrop.py', 'test_l1261.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                model=SPEC['sha256'], fields=list(FIELDS), pilot=PILOT, mid=MID)


def checked(folder, loc, suffix):
    meta = json.loads((folder / 'results/fit.json').read_text())['scores']
    path = folder / 'data' / (loc + suffix)
    check(digest(path) == meta['hashes'][loc], 'Snapshot')
    return path


def inputs(loc, task, path, small):
    if task == 'lists':
        rows = json.loads(checked(SLATES, loc, '.json').read_text())['rows']
        keys = [r[0] for r in rows[:2048]]
        code = LISTS
    else:
        rows = json.loads(checked(ROSTER, loc, '.json').read_text())['selected']
        keys = [q for r in rows for q in r[:2]]
        code = PROBES
    n = PILOT if small else len(keys)
    with np.load(checked(code, loc, '.npz'), allow_pickle=False) as f:
        check(len(f['qi']) == len(keys) == len(set(keys)), 'Roster')
        qi, qw = f['qi'][:n], f['qw'][:n]
    tab = pq.read_table(path, columns=['query_id', 'query'], use_threads=False,
                        filters=[('product_locale', '=', loc), ('split', '=', 'train'),
                                 ('query_id', 'in', keys[:n])])
    names = dict(zip(*tab.to_pydict().values(), strict=True))
    return [names[q] for q in keys[:n]], qi, qw


def stats(a):
    return summary(a['count'], a['value'], a['kept'], a['controls'])


@torch.inference_mode()
def run(small):
    idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = raw('examples')
    idle()
    model, tokenizer = load_model()
    check(tokenizer.is_fast, 'Offsets')
    history, hashes, prefix = {}, {}, {}
    for task in ('lists', 'probes'):
        for loc in ('es', 'jp'):
            key = task + '_' + loc
            qs, qi, qw = inputs(loc, task, path, small)
            rows, mid = [], {}
            for i in range(0, len(qs), PILOT):
                ix = slice(i, i + PILOT)
                rows.extend(chunk(qs[ix], model, tokenizer, qi[ix], qw[ix]))
                if i == 0:
                    prefix[key] = {k: sha256(v.tobytes()).hexdigest() for k, v in combine(rows).items()}
                    if not small:
                        check(prefix[key] == receipt('smoke')['scores']['prefix'][key], 'Prefix')
                if len(rows) == MID:
                    mid = stats(combine(rows))
                    print(key, 'mid', mid, flush=True)
            a = combine(rows)
            info = stats(a)
            check(info['deleted'] * 64 == info['zero'] + info['below'] + info['kept'], 'Responses')
            print(key, info, flush=True)
            history[str(len(history))] = dict(key=key, middle=mid, learned=dict(measure=info))
            if not small:
                fp = DATA / (key + '.npz')
                with fp.open('xb') as stream:
                    np.savez(stream, **a)
                hashes[key] = digest(fp)
    cells = [r['learned']['measure'] for r in history.values()]
    passed = not small and all(2 * r['changed'] >= r['queries'] for r in cells)
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.261 Token interventions', 'tokendrop', ('measure',), FIELDS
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
