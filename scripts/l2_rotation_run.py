"""L2.11b: compare three identity signals with the same two-matrix budget."""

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
from l2_angle_run import score
from l2_probe_run import read, SEED
from l2_rank import attach, project, RADII, spectrum
from l2_rank_run import prepare, PARENT
from l2_rotation import ARMS, assess, objective, unit
import l2_screen as base

RANK = '49b3810883133e6ccf72ba9e5cef9b2dc990bd41a5cd0642635301459e160a4b'


def inputs(cfg):
    root = base.ROOT / 'results/r1101'
    rc = read(root / 'receipt.json')
    check(not (root / 'failure.json').exists() and rc['parent'] == PARENT
          and read(root / 'done.json')['receipt'] == digest(root / 'receipt.json') == RANK,
          'Bad parent')
    for name, h in rc['code'].items():
        check(digest(base.CODE / name) == h, name)
    db, pred, goals, _ = prepare(cfg)
    for name in ('FreeGrade', 'FreeOrder'):
        path = root / (name + '.npz')
        check(digest(path) == rc['files'][path.name], name)
        with np.load(path, allow_pickle=False) as data:
            pred[name] = data['fit']
    return db, pred, goals


def train(predict, blocks, db, targets, sign):
    params = list(blocks.parameters())
    sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
    trace = []
    with torch.no_grad():
        for p in params:
            p.zero_()
    for step, start in enumerate(range(0, len(db['rows']), 4), 1):
        group = db['rows'][start:start + 4]
        blocks.zero_grad(set_to_none=True)
        losses = []
        for j, row in enumerate(group, start):
            z = predict(row)
            y = db['labels'][j]
            t = torch.tensor(sign * targets[j], device=z.device, dtype=torch.float64)
            u, no_target = unit(t, y)
            loss, silent = objective(z.double(), u, y)
            check(torch.isfinite(loss).item(), 'Nonfinite cosine')
            (loss / len(group)).backward()
            losses.append([row[0], loss.item(), int(silent.item()), int(no_target.item())])
        layers = []
        with torch.no_grad():
            for p, g, r in zip(params, sums, RADII, strict=True):
                g += p.grad.cpu().numpy()
                x, _ = project(g, r * step / 50., 'Free')
                p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
                layers.append(float(np.linalg.norm(x)))
        trace.append(dict(step=step, losses=losses, layers=layers))
        if step in (1, 25, 50):
            print('step', step, 'norms', layers)
    check(len(trace) == 50, 'Schedule')
    return trace


def run(out):
    cfg = base.setup()
    db, predictions, goals = inputs(cfg)
    base.save(out / 'lock.json', dict(config=cfg, parent=RANK, arms=ARMS, radii=RADII,
                                     training_rows=db['rows'], seed=SEED))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    db['lex'] = torch.as_tensor(db['lex'], device='cuda', dtype=torch.float32)
    db['labels'] = [torch.tensor(v, device='cuda') for v in
                    np.split(db['y'], db['sizes'].cumsum()[:-1])]
    cache = {}

    def predict(row, build=False):
        return sum(score(model, tok, db, cache, row, build))

    @torch.no_grad()
    def endpoint(build=False):
        return np.concatenate([predict(row, build).cpu().numpy() for row in db['rows']])

    check(np.array_equal(endpoint(True), predictions['zero']), 'Frozen drift')
    sanity = assess(dict(predictions, **{k: predictions['zero'] for k in ARMS}),
                    goals['Order'], db['y'], db['sizes'])['stats']
    for key, value in [('zero', .72387517), ('FreeGrade', .72730114), ('FreeOrder', .72730837)]:
        check(abs(sanity[key]['accuracy'] - value) < 1.e-8, 'Teacher pair drift')
    print('Verified frozen scores and identity readout')
    files, spectra, silent = {}, {}, {}
    for name in ARMS:
        print('Begin', name)
        target = goals['Permute' if name == 'Shuffle' else 'Order']
        trace = train(predict, blocks, db, target, -1 if name == 'Reverse' else 1)
        matrices = [p.detach().cpu().numpy() for p in blocks.parameters()]
        spectra[name] = [spectrum(x, r, 'Free') for x, r in zip(matrices, RADII, strict=True)]
        silent[name] = np.sum([v[2:] for row in trace for v in row['losses']], axis=0).tolist()
        predictions[name] = endpoint()
        data = out / (name + '.npz')
        with data.open('xb') as f:
            np.savez(f, fit=predictions[name], wo=matrices[0], lift=matrices[1])
        log = out / (name + '.json')
        base.save(log, dict(trace=trace, spectra=spectra[name]))
        files.update({p.name: digest(p) for p in (data, log)})
        print('Completed', name, spectra[name])
    return dict(**assess(predictions, goals['Order'], db['y'], db['sizes']),
                files=files, parent=RANK, silent=silent, spectra=spectra,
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
