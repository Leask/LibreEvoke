"""L2.14a: one global centering operation per list, same optimizer for all arms."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import DENSE
from l2_angle_run import score
from l2_order_run import SOURCE
from l2_probe_run import read, SEED
from l2_quantile import ARMS, assess, PERMUTATION, schedule, support
from l2_rank import attach, RADII, spectrum
from l2_rotation_run import inputs, RANK, train
import l2_screen as base


def prepare(cfg):
    # inputs() verifies the dense source, calibration and old isotonic targets.
    db, pred, old = inputs(cfg)
    root = base.ROOT / 'results/p902'
    scale = read(DENSE / 'receipt.json')['calibration']['dense']
    check(digest(root / 'receipt.json') == SOURCE
          and digest(root / 'scores.npz') == read(root / 'receipt.json')['scores'], 'Source')
    with np.load(root / 'scores.npz', allow_pickle=False) as f:
        raw = f['dense'] / scale
    teacher = [raw[a:b] for _, a, b in db['rows']]
    labels = np.split(db['y'], db['sizes'].cumsum()[:-1])
    goals, counts = schedule(teacher, labels)
    support(counts)
    check(all(np.array_equal(a, b) for a, b in zip(goals['Pool'], old['Order'], strict=True)), 'Pool')
    return db, pred, goals, counts


def run(out):
    cfg = base.setup()
    db, predictions, goals, counts = prepare(cfg)
    base.save(out / 'lock.json', dict(config=cfg, parent=RANK, teacher=SOURCE, arms=ARMS,
                                     radii=RADII, training_rows=db['rows'], seed=SEED,
                                     permutation=PERMUTATION, counts=counts))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    db['lex'] = torch.as_tensor(db['lex'], device='cuda', dtype=torch.float32)
    # One centering group per query; the unmodified human labels stay in db['y'].
    db['labels'] = [torch.zeros(int(n), device='cuda', dtype=torch.long) for n in db['sizes']]
    cache = {}

    def predict(row, build=False):
        return sum(score(model, tok, db, cache, row, build))

    @torch.no_grad()
    def endpoint(build=False):
        return np.concatenate([predict(row, build).cpu().numpy() for row in db['rows']])

    check(np.array_equal(endpoint(True), predictions['zero']), 'Frozen drift')
    print('Verified frozen endpoints', counts)
    files, spectra, silent = {}, {}, {}
    for name in ARMS:
        print('Begin', name)
        trace = train(predict, blocks, db, goals[name], 1)
        matrices = [p.detach().cpu().numpy() for p in blocks.parameters()]
        spectra[name] = [spectrum(x, r, 'Free') for x, r in zip(matrices, RADII, strict=True)]
        silent[name] = np.sum([v[2:] for row in trace for v in row['losses']], axis=0).tolist()
        predictions[name] = endpoint()
        log, data = (out / (name + ext) for ext in ('.json', '.npz'))
        with data.open('xb') as stream:
            np.savez(stream, fit=predictions[name], wo=matrices[0], lift=matrices[1])
        base.save(log, dict(trace=trace, spectra=spectra[name]))
        files.update({p.name: digest(p) for p in (data, log)})
        print('Completed', name)
    result = assess(predictions, goals['Quant'], db['y'], db['sizes'], silent['Quant'][1])
    return dict(**result, parent=RANK, files=files, counts=counts, silent=silent, spectra=spectra,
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
            torch.use_deterministic_algorithms(True)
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
