"""Within-market transfer to the unused suffix, without fitting."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import raw
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l1202_run import encode
from l1216_run import data
from l1245_run import SOURCE, SHA, inputs, combine
from l1246_run import LISTS
from l1292_run import checked
from l1293_run import MIX
from l1296_atomscale import FIELDS, evaluate, lex, score
from l1296_run import probe
from l1297_run import INPUTS as PRIOR, LAST as BANK
from l1298_familytail import (
    ARMS, DRAWS, N, PILOT, SEED, TOTAL, intervals, lexical, verdict, verify,
)

LAST = Path('../rankwindow-v1297')
INPUTS = {**PRIOR, SOURCE.name: SHA, LAST.name: '68f541121dbc6aed64c7e99886a051ed8cd37d76a7309e59767d269ce2948420'}


def config():
    files = ['l1-298-familytail.md', 'l1298_run.py', 'l1298_familytail.py', 'test_l1298.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, model=SPEC['sha256'],
                seed=SEED, draws=DRAWS, start=N, total=TOTAL)


def roster(loc, small, paths):
    scores = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    ids, labels = (SOURCE / 'data' / (loc + s) for s in ('-identity.json', '.json'))
    check(digest(ids) == scores['identity'][loc] and digest(labels) == scores['hashes'][loc], 'Roster')
    manifest = json.loads(ids.read_text())
    graded = json.loads(labels.read_text())
    check(manifest['rows'] == graded['rows'], 'Join')
    verify(dict(manifest, grades=graded['grades']), TOTAL[loc])
    length = N + PILOT if small else TOTAL[loc]
    return list(inputs(loc, scores, length, paths))


def load_heads(loc):
    # Prior checkpoints are keyed by destination, so invert for a local head.
    other = 'jp' if loc == 'es' else 'es'
    result = []
    for key, path in [(other, LAST), (other, BANK), (loc, LAST)]:
        history = json.loads((path / 'results/fit.json').read_text())['scores']['history']
        record = next(r for r in history.values() if r['site'] == key)
        check(record['source'] != key, 'Head mapping')
        with checked(BANK, key) as b, checked(path, key) as h:
            result.append((b['bank'], h['params'][:, 0]))
    return result


def transform(part, model, tokenizer):
    qs, ds, length, grade = part
    qi, qw = encode(qs, 'query', model, tokenizer)
    di, dw = encode(ds, 'document', model, tokenizer)
    return dict(qi=qi, qw=qw, di=di, dw=dw, length=length, grade=grade)


def measure(loc, rows, offsets, probes, heads):
    learned, outputs = {}, {}
    for i, (bank, t) in enumerate(heads):
        slates, _ = score(rows, bank, t)
        margins, _ = probe(loc, probes, bank, t)
        scores, cells, values = evaluate(rows, slates, offsets, margins)
        if not i:
            learned.update(scores)
            outputs = dict(slates=slates, margins=margins, cells=cells, values=values)
        else:
            learned[ARMS[6 + i]] = scores['relative']
            for k, x, axis in [('slates', slates, 1), ('margins', margins, 4),
                               ('cells', cells, 1), ('values', values, 2)]:
                outputs[k] = np.concatenate([outputs[k], x.take([0], axis=axis)], axis=axis)
    return learned, outputs


@torch.inference_mode()
def run(small):
    idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    heads = {k: load_heads(k) for k in TOTAL}
    paths = raw('examples'), raw('products')
    probes = data(PILOT // 2 if small else None)[0]
    idle()
    model, tokenizer = load_model()
    history, hashes, prefix = {}, {}, {}
    for loc in TOTAL:
        parts = roster(loc, small, paths)
        with checked(LISTS, loc) as f:
            for k, v in transform(parts[0], model, tokenizer).items():
                check(np.array_equal(v, f[k][:len(v)]), 'Original chunk')
        with checked(MIX, loc) as f:
            offsets = lex(lexical(parts, f['lex']), f['scale'])
        items = []
        for i, part in enumerate(parts[N // PILOT:]):
            items.append(transform(part, model, tokenizer))
            if i % 8 == 0:
                print(loc, 'held', sum(len(p['qi']) for p in items), flush=True)
        rows = combine(items)
        n = len(rows['qi'])
        check(n == (PILOT if small else TOTAL[loc] - N), 'Tail coverage')
        learned, out = measure(loc, rows, offsets, probes[loc], heads[loc])
        ci, draws = intervals(out['values'])
        saved = dict(**rows, offsets=offsets, **out, draws=draws)
        prefix[loc] = {}
        for k, v in saved.items():
            if k in ('draws', 'cells'):
                continue
            end = PILOT
            if k in ('di', 'dw', 'grade', 'offsets', 'slates'):
                end = len(items[0]['dw'])
            if k == 'margins':
                end = PILOT // 2
            prefix[loc][k] = sha256(v[:end].tobytes()).hexdigest()
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot prefix')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        record = dict(site=loc, lists=n, items=len(rows['di']), ci=ci, learned=learned,
                      **verdict(learned, ci))
        history[str(len(history))] = record
        print(loc, n, record['items'], learned['relative'], record['passed'], flush=True)
    passed = not small and all(r['passed'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.298 Family tail', 'familytail', ARMS, FIELDS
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
