"""L2.35 post-hoc mean versus within-list attribution on saved log ranks."""

import json
from pathlib import Path

import numpy as np

from l2_depth_ties import PARENT, sha
from l2_metrics import delta


def allocate(x, y, sizes):
    """Return the contributions to MAE reduction, not to score changes."""
    if (x.shape != y.shape or x.ndim != 1 or sizes.sum() != len(x)
            or (sizes <= 0).any() or not np.isfinite(x + y).all()):
        raise ValueError('Invalid paired error vectors')

    def average(v):
        return np.add.reduceat(v, np.r_[0, sizes.cumsum()[:-1]]) / sizes

    common = np.repeat(average(y - x), sizes)
    before, after = average(abs(x)), average(abs(y))
    shift = .5 * (before - average(abs(x + common)) + average(abs(y - common)) - after)
    relative = .5 * (before - average(abs(y - common)) + average(abs(x + common)) - after)
    if not np.allclose(shift + relative, before - after, rtol=0., atol=1.e-12):
        raise ValueError('Loss attribution mismatch')
    return shift, relative


def compare(arrays, name):
    n = arrays['sizes']
    teacher = arrays['WeMM_rank']
    x = arrays[name + '_rank'] - teacher
    y = arrays['Depth_rank'] - teacher
    shift, relative = allocate(x, y, n)
    return {k: delta(v, np.zeros(len(v))) for k, v in (
        ('mean', shift), ('relative', relative), ('improvement', shift + relative))}


def run(root):
    p = root / 'results/d3501'
    receipt = json.loads((p / 'receipt.json').read_text())
    if ((p / 'failure.json').exists() or sha(p / 'receipt.json') != PARENT
            or json.loads((p / 'done.json').read_text())['receipt'] != PARENT):
        raise ValueError('Missing parent')
    code = (Path(__file__), Path(__file__).with_name('l2_depth_ties.py'), Path(__file__).with_name('l2_metrics.py'))
    result = dict(parent=PARENT, code={f.name: sha(f) for f in code})
    for k in ('fit', 'rest'):
        path = p / (k + '.npz')
        if receipt['files'][path.name] != sha(path):
            raise ValueError('Score drift')
        with np.load(path, allow_pickle=False) as f:
            a = dict(f)
        result[k] = {name: compare(a, name) for name in ('Weight', 'Human', 'Grade', 'Sham')}
    return result


if __name__ == '__main__':
    print(json.dumps(run(Path(__file__).resolve().parents[2]), allow_nan=False))
