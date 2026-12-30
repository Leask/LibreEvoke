"""Test additive refit versus truncation of the interaction model."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1246_intervene import ARMS as ORIGINAL, FIELDS, PILOT, fit as baseline
from l1246_run import INPUTS, LISTS, background, subset
from l1247_interaction import ARMS, REPS, SEED, alignment, bootstrap, effect, fit, gate, replay

PARENT = Path('../intervene-v1246')
SHA = '8deb58db531c6f532ad9633b9e6e2361987ee4223c7acedd3980bbb0726085a7'
LOCALES = ('es', 'jp')


def config():
    files = ['l1-247-interaction.md', 'l1247_interaction.py', 'l1247_run.py', 'test_l1247.py']
    inputs = dict(INPUTS, **{PARENT.name: SHA})
    for name, sha in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=inputs, files={k: digest(Path(__file__).with_name(k)) for k in files},
                seed=SEED, arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, draws=REPS)


def load(folder, report, loc):
    path = folder / 'data' / (loc + '.npz')
    check(digest(path) == report['hashes'][loc], 'Inputs')
    return np.load(path, allow_pickle=False)


def run(small):
    prior, lists = [json.loads((f / 'results/fit.json').read_text())['scores'] for f in (PARENT, LISTS)]
    check(not prior['passed'], 'Prior training')
    probes = data(PILOT if small else None)[0]
    bank = background()
    sources, models, slates, flipped = {}, {}, {}, {}
    for i, src in enumerate(LOCALES):
        dst = LOCALES[1 - i]
        ref = prior['history'][str(i)]
        check((ref['source'], ref['destination']) == (src, dst), 'Mapping')
        n = PILOT if small else lists['history'][src]['n']
        with load(PARENT, prior, dst) as f:
            check(np.array_equal(f['bank'], bank), 'Statistics')
            rows = {k: f[k][:n] for k in ('rhs', 'gram', 'utility', 'flip')}
        with load(LISTS, lists, src) as f:
            slates[src] = subset(f, n)
        sources[src] = rows
        models[src] = fit(rows)
        original = baseline(rows, n)[0]
        flipped[src] = original['flip']
        check(np.allclose(original['joint'], models[src]['full'], atol=1.e-14, rtol=0.), 'Fit')
        if not small:
            check(np.array_equal(original['joint'], ref['beta']['joint']), 'Original')
            models[src]['full'] = original['joint']
            models[src]['delete'][:4] = original['joint'][:4]
    history, hashes = {}, {}
    for i, src in enumerate(LOCALES):
        dst = LOCALES[1 - i]
        model = models[src]
        rows = effect(model, sources[dst])
        stats = bootstrap(rows, SEED + i)
        local = effect(model, sources[src]).sum(0)
        scores, arrays = replay(slates[dst], probes[dst], bank, model, flipped[src])
        result = gate(scores, stats)
        history[str(i)] = dict(source=src, destination=dst, learned=scores, stats=stats,
                               training=(local[:-1] / local[-1]).tolist(), gate=result,
                               beta={k: v.tolist() for k, v in model.items()})
        print(src, dst, result, flush=True)
        if not small:
            check(stats['valid'] == REPS, 'No lost resamples')
            ref = prior['history'][str(i)]['learned']
            with load(PARENT, prior, dst) as f:
                for new, old in (('full', 'joint'), ('base', 'base'), ('raw', 'raw'),
                                 ('idf', 'idf'), ('reflect', 'reflect'), ('flip', 'flip')):
                    j, t = ARMS.index(new), ORIGINAL.index(old)
                    for item in ('steps', 'values'):
                        check(np.array_equal(arrays[item][:, j], f[item][:, t]), 'Replay')
                    check(np.array_equal(f['step_' + old], arrays['step_' + new]), 'Reversal steps')
                    check(scores[new] == ref[old], 'Metrics')
            path = DATA / (dst + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **arrays, effects=rows)
            hashes[dst] = digest(path)
    decision = {k: all(r['gate'][k] for r in history.values()) for k in ('harms', 'passed')}
    return dict(history=history, hashes=hashes, decision=decision, cosine=alignment(models, sources))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.247 Interaction audit', 'interaction', ARMS, FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    check(run(True) == receipt('smoke')['scores'], 'Pilot drift')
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
