"""L2.23a: JP intent fitting, ES cross-market transfer. Only historical TRAIN."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
from l2_factor_run import pair
from l2_intent import ARMS, KEYS, contrasts, decide, evaluate, objective
from l2_intent_data import B01, PARENT, market
from l2_probe_run import BUDGET, SEED, parent
from l2_rank import RADII, attach, project
import l2_screen as base


def fit(blocks, calc, labels, arm):
    params = list(blocks.parameters())
    sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
    steps = []
    for step, i in enumerate(range(0, len(labels), 4), 1):
        blocks.zero_grad(set_to_none=True)
        loss = objective(calc('jp', i, False) * labels[i:i + 4], arm)
        check(torch.isfinite(loss).item(), 'Training loss')
        loss.backward()
        norms = []
        with torch.no_grad():
            for p, g, radius in zip(params, sums, RADII, strict=True):
                g += p.grad.cpu().numpy()
                x, _ = project(g, radius * step / 101., 'Free')
                p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
                norms.append(float(np.linalg.norm(x)))
        steps.append(dict(step=step, loss=loss.item(), norms=norms))
    check(len(steps) == 101 and np.allclose(norms, RADII), 'Incomplete fit')
    return steps


def run(out):
    sha, _, _ = parent()
    check(sha == B01, 'Calibration mismatch')
    cfg = base.setup()
    seen = [set() for _ in range(4)]
    data = {k: market(k, seen, cfg) for k in ('jp', 'es')}
    y = data['jp']['labels'][:, :2].copy()
    wrong = np.random.default_rng(22301).permutation(y)
    changed = int(np.sum(y[:, 0] != wrong[:, 0]))
    check(0 < changed < len(y), 'Invalid sham')
    roster = {k: [v['source'], len(v['docs']), v['cap'], v['scale']] for k, v in data.items()}
    base.save(out / 'lock.json', dict(config=cfg, seed=SEED, shuffle=22301, changed=changed, arms=ARMS,
                                     radii=RADII, roster=roster, counts=list(map(len, seen)),
                                     parent=PARENT, budget=sha))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    files, cache = {}, {}

    @torch.no_grad()
    def reset():
        for p in blocks.parameters():
            p.zero_()

    def calc(loc, i, private):
        db = data[loc]
        span = slice(2, None) if private else slice(0, 2)
        qs = db['qs'][2 * i:2 * i + 8]
        docs = [d for row in db['docs'][i:i + 4] for d in row[span]]
        slot = cache.setdefault((loc, i, private), {})
        q, d, _ = pair(model, tok, db, qs, docs, slot, not slot, False)
        z = contrasts(q, d, private) / db['scale'] + db['offset'][i:i + 4, span, :]
        return z[:, :, 0] - z[:, :, 1]

    @torch.no_grad()
    def replay():
        for loc, db in data.items():
            db['offset'] = torch.as_tensor(db['lex'], device='cuda', dtype=torch.float32)
            q, d, _ = pair(model, tok, db, *db['prefix'], {}, True, False)
            for x, role, cap in [(q, 'q', 64), (d, 'd', db['cap'])]:
                f = BUDGET / (loc + '-multi-' + role + '.npz')
                target = cut(sparse.load_npz(f)[:len(x)], cap)
                check(np.array_equal(x.cpu().numpy(), target.toarray()), 'Prefix replay')
            probe = torch.cat([calc(loc, i, False) for i in range(0, 32, 4)])
            check(probe.shape == (32, 2) and torch.isfinite(probe).all() and probe.std() > 0, 'Smoke')
            print('Structural checks', loc, flush=True)

    @torch.no_grad()
    def measure(loc):
        db = data[loc]
        parts = []
        for i in range(0, len(db['docs']), 4):
            parts.append(torch.cat([calc(loc, i, private) for private in (False, True)], dim=1))
        raw = torch.cat(parts).cpu().numpy()
        check(raw.shape == db['labels'].shape and np.isfinite(raw).all(), 'Scoring')
        return raw

    reset()
    replay()
    for arm in ARMS:
        reset()
        train = torch.as_tensor(wrong if arm == 'Sham' else y, device='cuda')
        steps = fit(blocks, calc, train, arm)
        trace = out / (arm + '-trace.json')
        base.save(trace, dict(steps=steps))
        files[trace.name] = digest(trace)
        path = out / (arm + '-weights.npz')
        with path.open('xb') as stream:
            np.savez(stream, *[p.detach().cpu().numpy() for p in blocks.parameters()])
        files[path.name] = digest(path)
        print('Trained', arm, flush=True)

    results = {}
    for loc, db in data.items():
        raw = {}
        for arm in KEYS:
            reset()
            if arm != 'zero':
                path = out / (arm + '-weights.npz')
                check(digest(path) == files[path.name], 'Weights changed')
                with torch.no_grad(), np.load(path, allow_pickle=False) as f:
                    for i, p in enumerate(blocks.parameters()):
                        p.copy_(torch.from_numpy(f[f'arr_{i}']))
            raw[arm] = measure(loc)
            print('Scored', loc, arm, flush=True)
        reset()
        check(np.array_equal(raw['zero'], measure(loc)), 'Endpoint replay')
        cache.clear()
        path = out / (loc + '-scores.npz')
        with path.open('xb') as stream:
            np.savez(stream, labels=db['labels'], **raw)
        files[path.name] = digest(path)
        results[loc] = evaluate({k: z * db['labels'] for k, z in raw.items()})
    checks = decide(results)
    return dict(parent=PARENT, budget=sha, roster=roster, changed=changed, results=results,
                checks=checks, advance=all(checks.values()), files=files,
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
