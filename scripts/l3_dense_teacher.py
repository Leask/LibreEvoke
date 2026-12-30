"""Exact L2.88 WeMM forward for document-only timing in the L3 pilot."""

from functools import partial
import inspect
import json
from pathlib import Path
import platform
import sys
from typing import NamedTuple

import numpy as np

from l3_dense_pilot import prediction, read, witness
from l3_supply import require
from l3_supply_run import sha


PINS = {
    'l1_encode.py': '3017e96ead32cb7fc6befcd16b90f9f9b24730f3f43b38ad44bc3923a67e128b',
    'l11_encode.py': 'a52c7d4710691e9c4cf1920e79889d7d94a7d40e9c2517caca0885c1dc872b3c',
    'l11_pins.json': 'ee36e27f5fca0f9601494109d606bd1f3a545961a9b398e235cc9e306bab60fb',
    'l11_metrics.py': 'fba2344da5eb0f88512b04d0932e48b5dfb9a79d961b01936c2a7a2fde1829a8',
    'l12_witness.py': 'f8a11a88e8a724cac42a903f41eb46deca6bdf631032b0e2f6f1fbb51601cd8c',
    'l13_data.py': '0b9febc623f2a10ce04b0cf90834efc6fe4b49e4d21377b1abf7fb6c5963b9af',
    'l2_teacher_dense.py': '43dba5f0f9846984b7844a8fb6eecb9ef8340e16b77b865804551a4f18bab9e6',
    'l2_teacher_panel.py': 'dba281ddaa7347c79a351e119d6785b623fa5effc8eb5930f6e3878105021f9a',
    'l3_teacher_capacity.py': 'f8a400654811bb15db913dc099d13baff5993db50ec15d91476dd8eb83d92f8f',
}
TOKENIZER = '4773b760be4a316c71d9718cc4cd5299a876b326b7ab665d1184a9aeebb8b05b'
REVISION = '933e6effc473c65757727bc549102b4d4a275a27'
VERSIONS = ['2.9.1+cu128', '5.11.0', '0.22.2', '3.13.5', '2.5.5']


class Teacher(NamedTuple):
    encode: object
    sync: object
    predict: object
    check: object


def verify_probe(info):
    require(info['examples'] == 4 and info['dim'] == 4096
            and .998 < info['cos_min'] <= 1.000001 and 0 < info['peak_mib'] <= 22528
            and np.isfinite(info['seconds']) and info['seconds'] > 0, 'Batch probe')


def load(model):
    import tokenizers
    import torch
    import transformers
    from l11_encode import PINS as path, probe, wem
    from l2_teacher_dense import normalized
    from l2_teacher_panel import SEED, device
    from l3_teacher_capacity import render

    for filename, expected in PINS.items():
        source = path if filename == 'l11_pins.json' else Path(
            sys.modules[filename[:-3]].__file__)
        require(source.name == filename and sha(read(source)) == expected, 'Teacher code')
    versions = [str(torch.__version__), transformers.__version__, tokenizers.__version__,
                platform.python_version(), np.__version__]
    require(not torch.cuda.is_initialized() and versions == VERSIONS, 'Runtime')
    spec = json.loads(read(path))['9B']
    require(spec['sha'] == REVISION and spec['files']['tokenizer.json'] == TOKENIZER
            and SEED == 27001 and model.resolve() == model, 'Teacher identity')
    raw = read(model / 'tokenizer.json')
    require(sha(raw) == TOKENIZER, 'Tokenizer')
    tokenizer = tokenizers.Tokenizer.from_str(raw.decode())
    device()
    require(torch.initial_seed() == SEED and not torch.backends.cuda.matmul.allow_tf32
            and torch.cuda.device_count() == 1, 'Device')
    forward = wem(model, '9B')
    # Do not instantiate a second processor with potentially different defaults.
    closed = inspect.getclosurevars(inspect.unwrap(forward)).nonlocals
    processor = closed['processor']
    require(not closed['model'].training, 'Evaluation mode')
    probe_result = probe(forward, 4)
    verify_probe(probe_result)
    teacher = Teacher(partial(normalized, forward), torch.cuda.synchronize,
                      partial(prediction, tokenizer=tokenizer, render=render),
                      partial(witness, processor=processor, tokenizer=tokenizer, render=render))
    warm = ['Document', 'An example document.', 'Text ' * 10, 'Pilot ' * 128]
    teacher.check(warm)
    y = teacher.encode(warm, 'document')
    teacher.sync()
    require(np.all(np.abs(np.linalg.norm(y, axis=1) - 1.) <= 1.e-5), 'Warmup')
    return teacher, dict(probe=probe_result, versions=versions, revision=REVISION,
                         tokenizer=TOKENIZER, sources=PINS, seed=SEED, tf32=False,
                         warmup=sha(y), batch=4, role='document')
