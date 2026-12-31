"""Fixed-prefix probe: does conditioning improve the next choice given legal history?"""

from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import calibration, support
from l4_axis_fit import SEEDS
from l4_choice import dictionary, restore
from l4_decide import ROUTE
from l4_ladder import load
from l4_prior_final import sources
from l4_prior_fit import design, geometry, greedy, logits, network
from l4_prior_labels import constraints, legal, queries, read_rows, sample
from l4_repair import verified
from l4_response_fit import enable
from l4_run import check, save
from l4_switch_fresh import documents

DRAWS = 64


def viable(sets, paths, width):
    cube = np.zeros((width,) * 3, bool)
    for perm in permutations(sets.T):
        cube[perm] = True
    a, b, c = paths.T
    check(cube[a, b, c].all(), 'Illegal teacher')
    return np.stack([np.tile(cube.any((0, 1)), (len(a), 1)),
                     cube.any(2)[a], cube[a, b]], axis=1)


def matched(net, arm, batch, ids, paths, valid):
    steps = []
    for j in range(3):
        z = logits(net, arm, batch, ids, paths[:, :j])
        nll = torch.nn.functional.cross_entropy(z, paths[:, j], reduction='none')
        choice = z.argmax(1).cpu().numpy()
        hits = valid[np.arange(len(paths)), j, choice]
        per_path = np.column_stack((nll.cpu().numpy(), hits))
        steps.append(per_path.reshape(-1, DRAWS, 2).mean(1))
    return np.stack(steps, 1)


def probe(label, folder, table, unit, fit, seed, batch):
    rows = read_rows(folder, label)
    owner = {d: i // 3 for i, r in enumerate(rows) if r['side'] != 2
             for d in r['positive']}
    q = queries(folder, [label])
    ids = np.arange(len(table['keys']))
    problem = constraints(rows, q, ids, unit)
    rng = np.random.default_rng(41900 + seed)
    selected, examples, masks = [], [], []
    for doc, options, _ in legal(table, q, ids, problem, seed, both=True):
        path = sample(options, table['merit'][doc], rng, DRAWS)
        examples.append(path)
        selected.append(doc)
        masks.append(viable(options, path, 96))
    valid = np.vstack(masks)
    index = torch.as_tensor(np.repeat(selected, DRAWS), device='cuda')
    paths = torch.as_tensor(np.vstack(examples), device='cuda', dtype=torch.long)
    dim = batch[2].shape[-1] + 1 + batch[3].shape[-1]
    reference = load(fit, f'{label}{seed}')
    result = {'owners': np.array([owner[p] for p in selected])}
    for arm in 'SCRX':
        if arm == 'S':
            net = network(dim, seed, 'cuda')
        else:
            key = f'{label}{seed}' + ('C' if arm == 'X' else arm)
            net = restore(fit, key, dim, seed)
        replay = greedy(net, arm, batch, torch.arange(len(ids), device='cuda'))
        check(np.array_equal(replay, reference[arm]), 'Frozen prefix drift')
        result[arm] = matched(net, arm, batch, index, paths, valid)
    check(np.array_equal(result['X'][:, 0], result['C'][:, 0]), 'First decision')
    return result


@torch.inference_mode()
def main(out, name, pin):
    enable()
    _, evaluation = verified(name, pin)
    fresh, fit, bank, unit = sources(*evaluation['source'])
    table = load(bank, 'docs')
    _, d, _ = documents()
    idf, original = calibration('j18', ROUTE)
    check(original == unit, 'Changed unit')
    common = geometry(d, support(d, idf, 96), idf, dictionary(), 'cuda')
    panels = {'a': bank, 'b': bank, 'next': fresh}
    data = {label: [] for label in panels}
    for seed in SEEDS:
        batch = design(common, table, seed, 'cuda')
        for label, folder in panels.items():
            result = probe(label, folder, table, unit, fit, seed, batch)
            np.savez(out / f'{label}{seed}.npz', **result)
            data[label].append(result)
    data['cv'] = data['a'] + data['b']
    report = {}
    for key, cases in data.items():
        report[key] = {k: np.vstack([r[k] for r in cases]).mean(0).tolist() for k in 'SCRX'}
    save(out / 'summary.json', dict(source=[name, pin], results=report, draws=DRAWS))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
