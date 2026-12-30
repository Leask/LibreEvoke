"""Two isolated query feature producers. No labels, model discovery or launches."""

import json
from typing import NamedTuple

import numpy as np

from l3_dense_binding import student
from l3_dense_readout import Queries
from l3_query_frame import check
from l3_supply import require
from l3_supply_run import encode, sha
from l3_visibility import ROLES


MEDIA = frozenset(('<image>', '<video>', '<video_audio>', '<audio>', '<multi_images>'))


class Dense(NamedTuple):
    source: str
    vectors: np.ndarray
    lengths: tuple
    schedule: str
    floor: float


class Sparse(NamedTuple):
    source: str
    terms: tuple
    tokens: str
    keys: np.ndarray
    weights: np.ndarray
    vectors: np.ndarray
    ties: np.ndarray

    def row(self, i):
        return self.keys[i], self.weights[i], *self.vectors[i]


def windows(n):
    require(n >= 256, 'Query count')
    start = 0
    for stop in (32, 256, *range(512, n, 512), n):
        if stop > start:
            yield start, stop
            start = stop


def _unit(rows, count):
    require(rows.shape == (count, 4096) and rows.dtype.str == '<f4'
            and np.isfinite(rows).all()
            and np.all(abs(np.linalg.norm(rows, axis=1) - 1.) <= 1e-5), 'Query vectors')


def dense(panel, teacher, markers, guard):
    """Role-local L2.70a order; teacher.encode already includes FP32 normalization."""
    check(panel)
    require(MEDIA <= markers and all(x.startswith('<') for x in markers), 'Markers')
    questions = panel.questions
    require(not any('<' in q and any(x in q for x in markers) for q in questions),
            'Unsafe query marker')
    n = len(questions)
    vectors = np.empty((n, 4096), '<f4')
    schedule, lengths = [], []
    for start, stop in windows(n):
        guard()
        part = list(questions[start:stop])
        predicted = teacher.predict(part)
        require(len(predicted) == len(part)
                and all(type(x) is int and 0 < x <= 1024 for x in predicted),
                'Teacher length')
        require(predicted == teacher.check(part), 'Processor mismatch')
        lengths.extend(predicted)
        order = sorted(range(start, stop), key=lambda i: len(questions[i]))
        for i in range(0, len(order), 4):
            guard()
            ids = order[i:i + 4]
            rows = teacher.encode([questions[k] for k in ids], 'query')
            _unit(rows, len(ids))
            vectors[ids] = rows
            schedule.append(ids)
        if start == 0:
            solo = np.vstack([teacher.encode([text], 'query') for text in part[:2]])
            _unit(solo, 2)
            floor = float(np.min((solo.astype(float) * vectors[:2]).sum(1)))
            require(floor >= .998, 'Batch drift')
        teacher.sync()
    require(sorted(i for batch in schedule for i in batch) == list(range(n)), 'Query schedule')
    vectors.flags.writeable = False
    return Dense(panel.pin, vectors, tuple(lengths), sha(encode(schedule)), floor)


def teacher_inputs(model):
    """Return the locked teacher and full marker set, not a document receipt."""
    from l3_dense_pilot import read
    from l3_dense_teacher import TOKENIZER, load

    raw = read(model / 'tokenizer.json')
    require(sha(raw) == TOKENIZER, 'Teacher tokenizer')
    markers = MEDIA | {row['content'] for row in json.loads(raw)['added_tokens']}
    teacher, upstream = load(model)
    return teacher, markers, dict(role='query', prompt='processor(text=text)',
                                  upstream_warmup=upstream, markers=sha(encode(sorted(markers))))


def query_inputs(panel, tokenizer, probe):
    """Same raw text, independent lexical probe and mSlideOn token sequence."""
    check(panel)
    selected = dict(zip(panel.topics, panel.questions, strict=True))
    payloads = student(tokenizer, selected, 'query')
    terms = tuple(tuple(sorted(set(probe(q)))) for q in panel.questions)
    require(all(type(x) is str and x and '\0' not in x for row in terms for x in row),
            'Lexical input')
    codes = tuple(payloads[i] for i in panel.topics)
    for raw in codes:
        ids = np.frombuffer(raw, dtype='<u4')
        require(4 <= len(ids) <= 512 and tuple(ids[:2]) == (2, ROLES['query'])
                and ids[-1] == 1, 'Student query payload')
    return codes, terms


def sparse(panel, tokenizer, probe, predict, guard):
    """Development only. Never invoke this function to recreate tb3101."""
    require(panel.role in ('depth', 'general'), 'Reuse FIT')
    codes, terms = query_inputs(panel, tokenizer, probe)
    n = len(codes)
    arrays = dict(keys=np.empty((n, 64), '<i4'), weights=np.empty((n, 64), '<f4'),
                  vectors=np.empty((n, 2, 64, 128), '<f4'), ties=np.empty(n, '<i4'))
    for a in range(0, n, 8):
        guard()
        batch = predict(list(codes[a:a + 8]))
        for name, array in arrays.items():
            x, dst = batch[name], array[a:a + 8]
            require(x.dtype == dst.dtype and x.shape == dst.shape and np.isfinite(x).all(),
                    'Student feature type')
            dst[:] = x
        k, w, v, t = (x[a:a + 8] for x in arrays.values())
        require(0 <= k.min() and k.max() < 32768 and (np.diff(k) > 0).all()
                and w.min() >= 0 and w.max(1).min() > 0 and w.max() <= 65504.
                and np.array_equal(w, w.astype('f2')), 'Student support')
        live = w > 0
        require((t >= 0).all() and (t <= live.sum(1)).all()
                and np.allclose(np.linalg.norm(v, axis=-1), live[:, None], atol=1e-5, rtol=0)
                and not v.transpose(0, 2, 1, 3)[~live].any(), 'Student trace')
    for x in arrays.values():
        x.flags.writeable = False
    return Sparse(panel.pin, terms, sha(encode(list(map(sha, codes)))), **arrays)


def student_inputs(root):
    """Reuse the exact feature extraction stack inside an admitted GPU worker."""
    import torch
    from torch.nn.functional import normalize

    from l3_coupled_probe import load_model
    from l3_train_features import batch

    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] > 21 * 2 ** 30,
            'Student device')
    torch.manual_seed(31011)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load_model(root)
    model = model.cuda()
    tag = model.config.tokenizer_settings['query_prefix']
    require(tok.convert_tokens_to_ids(tag) == ROLES['query'] and not model.training
            and not model.settings['prompts']['query']
            and model.settings.get('query_max_active_dims') is None, 'Student query role')
    basis = normalize(model.head.W_enc.T.float() @ model.head.lift.weight.float(), dim=1)
    require(basis.shape == (32768, 128) and (basis.norm(dim=1) - 1).abs().max() < 1e-5,
            'Atom dictionary')

    @torch.no_grad()
    def predict(rows):
        return batch(model, 'query', rows, basis)

    return tok, predict


def pin(rows):
    """For an external receipt; not a trust anchor unless independently frozen."""
    def field(x):
        return [x.shape, x.dtype.str, sha(x)] if isinstance(x, np.ndarray) else x

    return sha(encode([type(rows).__name__, *map(field, rows)]))


def join(panel, codes, teacher, *, sparse_pin, dense_pin):
    """Require both independent terminal pins and a common ordered source."""
    check(panel)
    require(panel.role != 'fit' and codes.source == teacher.source == panel.pin,
            'Cross-role binding')
    require(pin(codes) == sparse_pin and pin(teacher) == dense_pin, 'Query artifact')
    topics = np.asarray(panel.topics, dtype='<i4')
    return Queries(topics, teacher.vectors, sha(teacher.vectors), codes.terms)
