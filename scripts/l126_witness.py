"""FIT-only title witness. No serving features and no change to model weights."""

import argparse
from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l14_teacher import REV, prompt, verify
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l16_teacher import assess
from l110_fresh import fingerprint
from l113_split import catalog
from l123_run import compare, margins, prepare, universe

PARENT = '1f83c1634ec14a38b0b1f4aacdd5b59803c4c52162f19e927e12a5565c08ba82'
CHUNK = 2048


def setup():
    files = ['l1-26-witness.md', 'l126_witness.py', 'test_l126.py']
    check(digest(Path('../interval-v125/results/fit.json')) == PARENT, 'Parent drift')
    inputs = [assess, prompt, catalog, prepare]
    deps = {fn.__module__: digest(Path(fn.__code__.co_filename)) for fn in inputs}
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, chunk=CHUNK, model=REV, deps=deps)


def texts(db):
    with chdir('../consensus-v113'):
        e, g, rows, family, n, extra, q, d = catalog()
        inv = receipt('inventory')
        check(fingerprint(extra) == inv['titles'] and len(d) == n == inv['size'], 'Text drift')
        check(digest(DATA / 'splits.npz') == inv['sha'], 'Inventory')
        with np.load(DATA / 'splits.npz', allow_pickle=False) as z:
            for k, v in [('edges', e), ('g', g), ('family', family), ('rows', rows)]:
                check(np.array_equal(z[k], v), k)
    pairs, _, _ = universe(rows, e.astype(int))
    check(np.array_equal(pairs[:, 1], db['ids']), 'Question order')
    return pairs, q, d + extra


def teacher():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = (Path('../models/Qwen/Qwen3-Reranker-0.6B') / REV).resolve()
    verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    model, info = AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), 'Weight mismatch')
    idle()
    return model.to('cuda').eval(), tok


def replay(left, right):
    err = float(np.abs(left - right).max())
    corr = float(np.corrcoef(left, right)[0, 1])
    check(err <= .75 and corr >= .995, 'Batch instability')
    return dict(err=err, corr=corr)


def chunks(block):
    sizes = []
    for mask in (block == 1, block != 1):
        part = np.flatnonzero(mask)
        check(len(part) >= 128, 'Small split')
        sizes.append(np.array_split(part, (len(part) + CHUNK - 1) // CHUNK))
    return sizes


def infer(db, small):
    pairs, q, d = texts(db)
    identity = dict(setup=setup(), keys=fingerprint(pairs.tolist()))
    bind(OUT / 'lock.json', identity)
    pilot, rest = chunks(db['block'])
    order = pilot if small else pilot + rest
    model, tok = teacher()
    values = np.full(len(pairs), np.nan)
    records = {}
    for j, idx in enumerate(order):
        dest = DATA / f'score-{j:03d}.npy'
        name = dest.stem
        path = OUT / (name + '.json')
        ids = fingerprint(idx.tolist())
        if path.exists():
            rec = receipt(name)
            check(rec['sha'] == digest(dest) and rec['ids'] == ids, 'Score drift')
        else:
            check(not dest.exists() and (small or j >= len(pilot)), 'Unsealed shard')
            start = time.monotonic()
            prompts = [prompt(q[i], d[k]) for i, k in pairs[idx]]
            pred = assess(prompts, model, tok)
            diag = {}
            if j == 0:
                repeat = assess(prompts[:128][::-1], model, tok)[::-1]
                diag = replay(pred[:128], repeat)
            with dest.open('xb') as stream:
                np.save(stream, pred, allow_pickle=False)
            bind(path, dict(ids=ids, sha=digest(dest), seconds=time.monotonic() - start,
                            size=len(idx), replay=diag))
        records[name] = digest(path)
        values[idx] = np.load(dest, allow_pickle=False)
        print(name, len(idx), round(receipt(name)['seconds'], 2), receipt(name)['replay'])
    check(np.array_equal(np.isfinite(values), np.isin(db['block'], [1]) if small
                         else np.ones(len(values), bool)), 'Coverage')
    return values, records


def controls(m, swap):
    c = (m[:, 0] - m[:, 1]) * .5
    return dict(common=np.column_stack([c, -c]),
                swapped=np.where(swap[:, None], -m[:, ::-1], m))


def evaluate(db, values, small):
    out = {}
    for key in ('dual', 'ordinary'):
        idx = db[key]
        if small:
            idx = idx[db['block'][idx[:, 0]] == 1]
        g = db['group'][idx[:, 0]]
        original = margins(db['sem'] + db['bm'], idx)
        m = margins(values, idx)
        check(np.isfinite(m).all(), 'Missing prediction')
        arms = dict(frozen=original, learned=m, strict=m - .25)
        if key == 'dual':
            swap = np.random.default_rng(12601).integers(0, 2, len(idx)).astype(bool)
            arms.update(controls(m, swap))
        info = compare(arms, g, db['links'], key == 'dual')
        info['tied'] = int((m == 0.).any(1).sum())
        info['missed'] = int((~(m > 0.).all(1) & ~(original > 0.).all(1)).sum())
        out[key] = info
        print(key, len(idx), 'ties', info['tied'],
              {k: round(v['mean'] * 100, 4) for k, v in info['arms'].items()})
        if not small:
            check(info['arms']['frozen']['wins'] == (3040 if key == 'dual' else 320852),
                  'Baseline drift')
    return out


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    small = mode == 'smoke'
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    idle()
    db = prepare()
    if not small:
        check(receipt('smoke')['lock'] == digest(OUT / 'lock.json'), 'Smoke drift')
    values, files = infer(db, small)
    scores = evaluate(db, values, small)
    meta = dict(lock=digest(OUT / 'lock.json'), scores=scores, files=files,
                peak=torch.cuda.max_memory_allocated())
    if not small:
        Task.set_offline(True)
        task = Task.init(project_name='LibEvoke/L1', task_name='L1.26 Offline witness',
                         auto_connect_frameworks=False, auto_connect_arg_parser=False,
                         auto_resource_monitoring=False, reuse_last_task_id=False)
        expected = {}
        try:
            task.connect(setup())
            for key, result in scores.items():
                for arm, row in result['arms'].items():
                    expected[key + '-' + arm] = [row['mean']]
                    task.get_logger().report_scalar(key, arm, row['mean'], iteration=0)
        finally:
            task.close()
        meta.update(trace=verify_trace(dict(losses=expected)), smoke=digest(OUT / 'smoke.json'))
    bind(dest, meta)


if __name__ == '__main__':
    main()
