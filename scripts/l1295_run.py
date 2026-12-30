"""Lock shadow query supports before computing protected TRAIN bounds."""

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
from l1202_crosscodes import WIDTH
from l1216_run import data
from l1246_run import LISTS
from l1261_run import inputs
from l1291_run import INPUTS as PRIOR
from l1292_run import checked
from l1295_reservemix import ARMS, FIELDS, PILOT, chunk, evaluate

LAST = Path('../mixreach-v1294b')
ROLES = Path('../roleview-v1291')
INPUTS = {
    **PRIOR,
    ROLES.name: '336f87d8827965bf864024e36b57c9f26665f28739cf6890d98dbe4fab6fc753',
    LAST.name: '5cb6a447f6a184084fda25ad67fc2084ad7138a4611373fdb133a8344ff3987a',
}


def config():
    files = ['l1-295-reservemix.md', 'l1295_run.py', 'l1295_reservemix.py', 'test_l1295.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                model=SPEC['sha256'], arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


@torch.inference_mode()
def encode(small):
    idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = raw('examples')
    idle()
    model, tokenizer = load_model()
    reserves = {}
    for loc in ('es', 'jp'):
        qs, ids, _ = inputs(loc, 'probes', path, small)
        with checked(ROLES, 'probes_' + loc) as f:
            old = f['view']
        parts = []
        for i in range(0, len(qs), 2 * PILOT):
            sl = slice(i, i + 2 * PILOT)
            parts.append(chunk(qs[sl], model, tokenizer, ids[sl], old[sl]))
        reserves[loc] = np.concatenate(parts)
    return reserves


def run(small):
    reserve = encode(small)
    rows = data(PILOT if small else None)[0]
    prefix, history, hashes = {}, {}, {}
    for loc, d in rows.items():
        n = len(d['qi'])
        check(len(reserve[loc]) == n, 'Query count')
        with checked(LISTS, loc) as f:
            ids = f['di']
            df = np.bincount(ids[ids >= 0], minlength=WIDTH)
        with checked(LAST, loc) as f:
            baseline = f['baseline'][:n // 2]
            radius = f['effect'][:n, 0]
        learned, picks = evaluate(d, reserve[loc], df, baseline, radius)
        saved = dict(shadow=reserve[loc], df=df.astype('i4'), picks=picks)
        prefix[loc] = {k: sha256((v if k == 'df' else v[:2 * PILOT]).tobytes()).hexdigest()
                       for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Prefix')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[str(len(history))] = dict(site=loc, learned=learned)
        print(loc, learned['union'], flush=True)
    passed = not small and all(r['learned']['union']['necessary'] >= 5 for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.295 Reserve reach', 'reservemix', ARMS, FIELDS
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
