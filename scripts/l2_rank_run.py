"""L2.11a isolated FIT run. One immutable six-cell factorial."""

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
from l2_assignment_fit import artifacts
from l2_order import ARMS
from l2_order_run import source, SOURCE
from l2_probe_run import BUDGET, parent, read, SEED
from l2_rank import assess, attach, CELLS, MODES, project, RADII, spectrum
import l2_screen as base

PARENT = '20482490ee280a105e1d53bbcedc4f7a0538492dc142ed41b0d4e42846ffd30f'


def prepare(cfg):
    path = base.ROOT / 'results/x901'
    rc = read(path / 'receipt.json')
    check(not (path / 'failure.json').exists()
          and read(path / 'done.json')['receipt'] == digest(path / 'receipt.json') == PARENT
          and digest(path / 'lock.json') == rc['lock'], 'Predecessor')
    old = read(path / 'lock.json')
    if cfg is not None:
        for k, v in old['config'].items():
            if k == 'code':
                for name, h in v.items():
                    if name.startswith('l2') and name.endswith('.py'):
                        check(cfg[k][name] == h, name)
            else:
                check(cfg[k] == v, k)
    _, info, _ = parent()
    spec = info['calibration']
    check(spec == old['scale'] and old['cap'] == info['cap'] == 348, 'Budget')
    qs, ds, sizes, grade = base.panel('jp', 1536, old['config'])
    rows = old['training_rows']
    check(len(rows) == 199 and len(ds) == 25865 and old['seed'] == SEED, 'FIT')
    goals, support = source(rows, grade)
    _, _, fit = artifacts()
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:len(ds)]
    db = dict(qs=qs, docs=ds, cap=348, scale=spec['scale']['matched'], rows=rows,
              lex=spec['alpha'] * lex / spec['scale']['lexical'],
              y=np.concatenate([grade[a:b] for _, a, b in rows]),
              sizes=np.array([b - a for _, a, b in rows]))
    return db, fit, goals, support


def train(predict, blocks, rows, targets, mode):
    params = list(blocks.parameters())
    sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
    trace = []
    with torch.no_grad():
        for p in params:
            p.zero_()
    for step, start in enumerate(range(0, len(rows), 4), 1):
        group = rows[start:start + 4]
        blocks.zero_grad(set_to_none=True)
        losses = []
        for j, row in enumerate(group, start):
            z = predict(row)
            t = torch.as_tensor(targets[j] - targets[j].mean(), device=z.device, dtype=z.dtype)
            loss = .5 * (z - z.mean() - t).square().mean()
            check(torch.isfinite(loss).item(), 'Nonfinite loss')
            (loss / len(group)).backward()
            losses.append(loss.item())
        record = []
        with torch.no_grad():
            for p, g, r in zip(params, sums, RADII, strict=True):
                g += p.grad.cpu().numpy()
                x, energy = project(g, r * step / 50., mode)
                p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
                record.append([float(np.linalg.norm(g)), energy, float(np.linalg.norm(x))])
        trace.append(dict(step=step, losses=losses, layers=record))
        if step in (1, 25, 50):
            print('step', step, 'loss', float(np.mean(losses)))
    check(len(trace) == 50, 'Schedule')
    return trace


def run(out):
    cfg = base.setup()
    db, predictions, goals, support = prepare(cfg)
    base.save(out / 'lock.json', dict(config=cfg, parent=PARENT, teacher=SOURCE,
                                     arms=CELLS, radii=RADII, training_rows=db['rows'],
                                     seed=SEED, optimizer='linearized cumulative gradients'))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    check([tuple(p.shape) for p in blocks.parameters()] == [(768, 1152), (768, 128)], 'Shape')
    db['lex'] = torch.as_tensor(db['lex'], device='cuda', dtype=torch.float32)
    cache = {}

    def predict(row, build=False):
        return sum(score(model, tok, db, cache, row, build))

    @torch.no_grad()
    def endpoint(build=False):
        return np.concatenate([predict(row, build).cpu().numpy() for row in db['rows']])

    check(np.array_equal(endpoint(True), predictions['zero']), 'Frozen drift')
    print('Verified all frozen endpoints')
    files, spectra = {}, {}
    for mode in MODES:
        for target in ARMS:
            name = mode + target
            print('Begin', name)
            trace = train(predict, blocks, db['rows'], goals[target], mode)
            matrices = [p.detach().cpu().numpy() for p in blocks.parameters()]
            spectra[name] = [spectrum(x, r, mode) for x, r in zip(matrices, RADII, strict=True)]
            predictions[name] = endpoint()
            data = out / (name + '.npz')
            with data.open('xb') as f:
                np.savez(f, fit=predictions[name], wo=matrices[0], lift=matrices[1])
            log = out / (name + '.json')
            base.save(log, dict(trace=trace, spectra=spectra[name]))
            files.update({p.name: digest(p) for p in (data, log)})
            print('Completed', name, spectra[name])
    return dict(**assess(predictions, goals['Order'], db['y'], db['sizes']),
                files=files, parent=PARENT, support=support, spectra=spectra,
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
