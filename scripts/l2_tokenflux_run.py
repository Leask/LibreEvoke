"""Collect WeMM response differences from A+B. No new title encodings."""

import argparse
import fcntl
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l11_encode import PINS, probe, verify, wem
from l12_witness import idle
from l2_angle_parent import DENSE
from l2_bank_run import W_SHA
from l2_dense_run import BATCH, LOADER, PINS_SHA, encode
from l2_exposure_run import dense_input
from l2_groups_run import cohort
from l2_merge_run import source
from l2_probe_run import read
from l2_tokenflux import assemble, spans
import l2_screen as base


def plan(db, rows):
    folder = base.ROOT / 'models/mSlideOn' / base.MULTI
    verify(folder, dict(files=base.FILES))
    config = read(folder / 'config.json')
    check(config['inference']['prompts']['query'] == ''
          and config['tokenizer_settings']['query_prefix'], 'Unexpected prompt')
    tok = base.hf.AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    check(tok.is_fast, 'Need offset mapping')
    rng = np.random.default_rng(23001)
    result, ids = [], []
    for i, _, _ in rows:
        text = db['qs'][i].strip()
        rec = tok(text, return_offsets_mapping=True, return_special_tokens_mask=True)
        check(rec.special_tokens_mask[0] == 1, 'Missing initial marker')
        items = spans(text, rec.offset_mapping, rec.special_tokens_mask, rng)
        ids.extend(rec.input_ids[p - 1] for p, _, _, _ in items)
        result.append(items)
    return result, np.array(ids, dtype=np.int64)


def run(out):
    cfg = base.setup()
    db, sha, sizes, keep, _, _, _ = source()
    rows, _ = cohort(db, sizes, keep)
    check(digest(DENSE / 'receipt.json') == W_SHA and digest(PINS) == PINS_SHA
          and digest(Path(wem.__code__.co_filename)) == LOADER, 'Model or scores changed')
    (dq, dd), ref, dc = dense_input(sizes)
    items, token_ids = plan(db, rows)
    shape = np.array([len(x) for x in items])
    check((shape > 1).sum() >= 128 and shape.sum() >= 512, 'Not enough distinct edits')
    print('Readable spans', int(shape.sum()), 'queries', int((shape > 1).sum()), flush=True)
    base.save(out / 'lock.json', dict(budget=sha, dense=W_SHA, pins=PINS_SHA, loader=LOADER,
                                     config=cfg, batch=BATCH, seed=23001, rows=rows))
    check(torch.cuda.mem_get_info()[0] > 21 * 2**30, 'Insufficient free VRAM')
    encoder = wem(base.OLD / 'text-v1/models/9B', '9B')
    stability = probe(encoder, BATCH)
    base.save(out / 'probe.json', stability)
    cache = {db['qs'][i]: dq[i] for i, _, _ in rows}
    results, coordinates, norms = [], [], []
    saved = {}
    calls = 0
    for a, b in [(0, 32), (32, len(rows))]:
        fresh = list(dict.fromkeys(t for group in items[a:b] for _, _, _, t in group if t not in cache))
        if fresh:
            vecs = encode(encoder, fresh, 'query')
            cache.update(zip(fresh, vecs, strict=True))
            calls += len(fresh)
        start = len(results)
        for (_, lo, hi), group in zip(rows[a:b], items[a:b], strict=True):
            response = assemble(group, cache, dd[lo:hi], 4096)
            norms.append(float(np.linalg.norm(response)))
            coordinates.extend(item[:3] for item in group)
            results.append(response.ravel())
        if a == 0:
            check(sum(x > 1.e-6 for x in norms) >= 4, 'No response in prefix')
            prefix = np.concatenate(results)
            with (out / 'prefix.npz').open('xb') as f:
                np.savez(f, values=prefix)
        check(len(results) - start == b - a, 'Missing rows')
        print('Verified through', b, 'new encodings', calls, flush=True)
    values = np.concatenate(results)
    check(np.array_equal(values[:len(prefix)], prefix), 'Prefix changed')
    ids = np.array(coordinates)
    norms = np.array(norms)
    eligible = norms > 1.e-6
    check(len(ids) == len(token_ids) == shape.sum() and np.isfinite(norms).all(), 'Broken responses')
    titles = np.concatenate([np.arange(lo, hi) for _, lo, hi in rows])
    with (out / 'flux.npz').open('xb') as f:
        np.savez(f, values=values, counts=shape, eligible=eligible, coords=ids, token_ids=token_ids,
                 full=ref[titles].astype(float) / dc['dense'])
    for name in ['prefix.npz', 'flux.npz', 'probe.json']:
        saved[name] = digest(out / name)
    return dict(advance=bool(eligible.sum() >= 128 and shape[eligible].sum() >= 512),
                budget=sha, dense=W_SHA, probe=stability, files=saved, calls=calls,
                positions=int(len(ids)), used=int(shape[eligible].sum()), eligible=int(eligible.sum()),
                counts=np.bincount(shape, minlength=7).tolist(), norm=np.percentile(norms, [0, 50, 95, 100]).tolist(),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU or name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
