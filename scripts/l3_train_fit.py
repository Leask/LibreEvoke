"""Run the locked 256-topic T2 TRAIN experiment on immutable features."""

from io import BytesIO
import json
import os

import numpy as np
import torch

from l3_supply import require
from l3_supply_run import ROOT, save, sha
from l3_train_eval import evaluate
from l3_train_features import SOURCE_PIN, prefix, validate
from l3_train_learn import Inputs, calibration, fit
from l3_train_reader import pinned


PARENT = '5a1a347c68e71a794b53bf3979b0955a8d10d5b1231534b7cf4132e87e3aa9ee'
SEEDS = (31011, 31013, 31019)
ARMS = {
    'coarse': ('blind', 'coarse'),
    'blind': ('blind', 'blind'),
    'first': ('first', 'observed'),
    'second': ('second', 'observed'),
    'matched': ('both', 'matched'),
    'both': ('both', 'observed'),
    'noise': ('noise', 'observed'),
}
MASKS = dict(blind=(0, 0), first=(1, 0), second=(0, 1), both=(1, 1), noise=(1, 1))


def directions(arm):
    labels = torch.tensor(json.loads(prefix(arm, 256)), dtype=torch.long)
    require(labels.shape == (256, 2) and labels.abs().eq(torch.tensor(MASKS[arm])).all(),
            'Disclosure')
    return labels


def inputs():
    folder = ROOT / 'results/tb3101'
    rec = json.loads(pinned(folder / 'receipt.json', PARENT))
    require(rec['result']['draw'] == SOURCE_PIN
            and json.loads((folder / 'done.json').read_bytes()) == {'sha256': PARENT}
            and not os.path.lexists(folder / 'failure.json'), 'Feature lineage')
    blocks = []
    for name, n in [('block-0-32.npz', 32), ('block-32-256.npz', 224)]:
        path = folder / name
        raw = pinned(path, rec['result']['files'][name])
        with np.load(BytesIO(raw), allow_pickle=False) as saved:
            x = {k: saved[k] for k in saved.files}
        hits = validate(x)
        require(len(hits) == n, 'Feature prefix')
        blocks.append((x['vectors'][:, 0], x['vectors'][:, 1], x['qw'], hits, x['lex']))
    data = Inputs(*(torch.from_numpy(np.concatenate(group)).double()
                    for group in zip(*blocks, strict=True)))
    lex = np.asarray([x[1] for x in json.loads(prefix('inputs', 256))])
    require(np.array_equal(data.lexical.numpy(), lex), 'Lexical replay')
    return data


def run(out):
    require(not torch.cuda.is_initialized() and torch.get_num_threads() == 1, 'CPU only')
    torch.use_deterministic_algorithms(True)
    data = inputs()
    scale = calibration(data)
    files, fits, schedules = {}, {}, {}
    for seed in SEEDS:
        for protect in (False, True):
            for arm, (source, field) in ARMS.items():
                name = f'{seed}-{int(protect)}-{arm}'
                params, trace, schedule = fit(
                    data, directions(source), field, scale, seed, protect)
                require(schedules.setdefault(str(seed), schedule) == schedule, 'Schedule drift')
                file = name + '.npy'
                with (out / file).open('xb') as f:
                    np.save(f, params.numpy(), allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                files[file] = sha((out / file).read_bytes())
                files[name + '.json'] = save(out / (name + '.json'), trace)
                fits[name] = dict(arm=arm, protect=protect, seed=seed,
                                  start=trace[0][0], end=trace[-1][0], norm=trace[-1][1])
            print('Fit', seed, int(protect), len(fits), flush=True)

    require(len(set(schedules.values())) == 3 and len(fits) == 42, 'Missing fits')
    truth = directions('both')
    base, ref = evaluate(data, torch.zeros((128, 128), dtype=torch.double), scale, truth)
    for name, row in fits.items():
        with (out / (name + '.npy')).open('rb') as f:
            params = torch.from_numpy(np.load(f, allow_pickle=False))
        stats, _ = evaluate(data, params, scale, truth, ref)
        row.update(stats)
        if row['arm'] == 'both':
            expected = stats['true_loss'] + .5 * stats['drift_rms'] ** 2 * row['protect']
            require(abs(expected - row['end']) < 1e-12, 'Objective readback')
    require(all(sha((out / file).read_bytes()) == pin for file, pin in files.items()),
            'Fit drift')
    return dict(draw=SOURCE_PIN, features=PARENT, scope='T2 TRAIN fit only',
                scale=scale._asdict(), schedules=schedules, steps_per_fit=64,
                files=files, baseline=base, fits=fits)
