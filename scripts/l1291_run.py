"""Replay the original GPU batches, measuring prefix and pooling task."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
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
from l1239_run import head
from l1261_run import inputs
from l1289_slotmoment import design
from l1291_roleview import CELLS, FIELDS, MID, PILOT, chunk, features, summary

PREVIOUS = Path('../pairmoment-v1290')
INPUTS = {
    ROSTER.name: PROBE_SHA, PROBES.name: PROBE_CODES,
    SLATES.name: SLATE_SHA, LISTS.name: PRIOR[LISTS.name],
    'tokendrop-v1261': '2adc7b23a6ccfcb96e9b1f42947d353cd71c6b1acdba937b5cdb12ce62bf18c3',
    PREVIOUS.name: 'c6bd3aa6bd9afef04bff1981943244d7b9e2d0feb5aa127874d34301ee88bbec',
}


def config():
    files = ['l1-291-roleview.md', 'l1291_run.py', 'l1291_roleview.py', 'test_l1291.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                model=SPEC['sha256'], cells=list(CELLS), fields=list(FIELDS), pilot=PILOT, mid=MID)


def stats(a, n=None):
    return summary(*(a[k][:n] for k in ('view', 'skipped', 'energy')))


@torch.inference_mode()
def run(small):
    idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = raw('examples')
    bank = head()[0]
    idle()
    model, tokenizer = load_model()
    check(model.config.skip_token_ids, 'Missing document mask')
    check(model.settings['prompts'] == dict(query='query: ', document='document: '), 'Prompts')
    history, hashes, prefix = {}, {}, {}
    for task in ('lists', 'probes'):
        for loc in ('es', 'jp'):
            key = task + '_' + loc
            qs, qi, qw = inputs(loc, task, path, small)
            x = design(dict(qi=qi, qw=qw), bank)
            parts = []
            for i in range(0, len(qs), PILOT):
                ix = slice(i, i + PILOT)
                v, k = chunk(qs[ix], model, tokenizer, qi[ix], qw[ix])
                r, e = features(v, x[ix])
                part = dict(view=v, skipped=k, residual=r, energy=e)
                if i == 0:
                    prefix[key] = {name: sha256(val.tobytes()).hexdigest() for name, val in part.items()}
                    if not small:
                        check(prefix[key] == receipt('smoke')['scores']['prefix'][key], 'Prefix')
                parts.append(part)
                if i + len(v) == MID:
                    print(key, 'mid', stats(combine(parts)), flush=True)
            a = combine(parts)
            info = stats(a)
            print(key, info, flush=True)
            history[str(len(history))] = dict(key=key, middle=stats(a, MID), learned=dict(measure=info))
            if not small:
                fp = DATA / (key + '.npz')
                with fp.open('xb') as stream:
                    np.savez(stream, **a)
                hashes[key] = digest(fp)
    cells = [r['learned']['measure'] for r in history.values()]
    passed = not small and all(2 * r['usable'] >= r['queries'] for r in cells)
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def combine(parts):
    return {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.291 Role views', 'roleview', ('measure',), FIELDS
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
