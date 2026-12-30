"""L4.16. Fit claims, fresh request frames, no extra human judgments."""

import gc
from pathlib import Path
import sys

import numpy as np
import torch

from l4_abstain import teaching
from l4_axis import intent, panel
from l4_encode import Encoder, record
from l4_judge import offline_logits
from l4_kp_eval import frozen
from l4_ps_encode import request
from l4_ps_judge import TASK
from l4_run import ROOT, check, save, verify
from l4_score import array_digest
from l4_witness import TEACHER

MODEL = 'd322554279169f33ee53c2648fe9311a5ac5b6de5d9101a31b73664139722eae'
FRAMES = {
    'B': ('What evidence makes a case for the following claim? {}',
          'What evidence makes a case against the following claim? {}'),
    'C': ('Consider the claim: {}\nWhy might someone agree with it?',
          'Consider the claim: {}\nWhy might someone disagree with it?'),
}


def direction(text):
    for pair in FRAMES.values():
        for sign, frame in zip((1, -1), pair, strict=True):
            start, end = frame.split('{}')
            if (text.startswith(start) and text.endswith(end)
                    and text[len(start):len(text) - len(end)].strip()):
                return sign
    return intent(text)


def rephrase(rows, view):
    result = []
    for i in range(0, len(rows), 3):
        claim = rows[i]['query'][len(request(0, '')):]
        for side, row in enumerate(rows[i:i + 3]):
            check(not row['dev'] and row['query'] == request(side, claim),
                  'Unrecognized fit claim')
            text = FRAMES[view][side].format(claim) if side < 2 else row['query']
            check(direction(text) == intent(row['query']), 'Intent drift')
            result.append(dict(row, query=text))
    return result


def agreement(rows, scores):
    contrasts = []
    for i in range(0, len(rows), 3):
        z = scores[i] - scores[i + 1]
        contrasts.extend(z[rows[i]['positive']])
        contrasts.extend(-z[rows[i + 1]['positive']])
    check(len(contrasts) == 381 and np.isfinite(contrasts).all(), 'Coverage')
    return float(np.mean(np.array(contrasts) > 0))


def encode(out, rows, q, variants):
    enc = Encoder()
    with torch.inference_mode():
        def one(text):
            return enc.row('query', text, reserves=True)[0]

        def match(row, i):
            check(all(np.array_equal(row[k], q[k][i]) for k in q), 'Replay')

        for i, row in enumerate(rows):
            match(one(row['query']), i)
        batch = [one(row['query']) for row in variants]
        for i in range(2, len(rows), 3):
            match(batch[i], i)
        for i in reversed(range(0, len(rows), 3)):
            trial = one(variants[i]['query'])
            check(all(np.array_equal(trial[k], batch[i][k]) for k in q), 'Repeat')
    check(not enc.counts['clipped'], 'Clipped')
    record(out, 'queries', [{k: row[k] for k in q} for row in batch])


def main(out, view):
    docs, rows, q, d = panel(False)
    variants = rephrase(rows, view)
    encode(out, rows, q, variants)
    with np.load(out / 'queries.npz', allow_pickle=False) as data:
        new = dict(data)
    meta = dict(view=view, base=array_digest(frozen(docs, variants, new, d)[0]['F']))
    if view == 'B':
        gc.collect()
        torch.cuda.empty_cache()
        old = teaching('j22', TEACHER, frozen(docs, rows, q, d)[0]['F'])
        cases = [(i, j) for i, row in enumerate(variants) if i % 3 != 2
                 for j in row['positive'] + row['negative']]
        check(len(set(cases)) == len(cases) == 762, 'Pair count')
        tasks = [(variants[i]['query'], docs[j]['text']) for i, j in cases]
        folder = verify(ROOT / 'runs/j21', MODEL)
        scores, info = offline_logits(tasks, TASK, folder, 16)
        teacher = np.full_like(old, np.nan)
        for (i, j), value in zip(cases, scores, strict=True):
            teacher[i, j] = value
        acc = [agreement(rows, old), agreement(variants, teacher)]
        meta.update(agreement=acc, info=info, model=MODEL, admitted=min(acc) >= .95)
        np.save(out / 'teacher.npy', teacher, allow_pickle=False)
    save(out / 'summary.json', meta)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
