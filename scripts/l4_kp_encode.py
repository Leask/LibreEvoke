"""ArgKP full-library replay, cold smoke stages must agree before expansion."""

import json
from pathlib import Path
import sys
import time

import numpy as np

import l4_argkp
import l4_encode
from l4_encode import Encoder, array_digest, record
from l4_run import ROOT, check, save, sha, verify
from l4_score import LEX, encoded, lexical, semantic, traverse
from l4_wikiqa import digest


def data():
    src = verify(ROOT / 'runs/g01',
                 'd9acb62addab75ed7d4472d44c31f0f06aa09b410c432fc29166617cc5e8579a')
    check(sha(src.parent / 'src/l4_argkp.py') == sha(Path(l4_argkp.__file__)),
          'Supply changed')
    docs, rows, info = l4_argkp.read(src)
    check(info == dict(topics=24, groups=24, docs=5583, queries=207, conflicts=0)
          and sum(r['dev'] for r in rows) == 70 and sum(d['dev'] for d in docs) == 1842,
          'Split changed')
    return docs, rows


def inputs(phase, docs, rows):
    fit = [r for r in rows if not r['dev']][:32]
    if phase == 'allq':
        return dict(query=[r['query'] for r in rows])
    qs = [r['query'] for r in fit]
    if phase == 'bank':
        return dict(query=qs, document=[d['text'] for d in docs])
    sampled = sorted({r[k][0] for r in fit for k in ('positive', 'negative')})
    check(all(not docs[i]['dev'] for i in sampled), 'Held document')
    train = [d['text'] for d in docs if not d['dev']]
    long, short = max(train, key=len), min(train, key=len)
    stress = (long + ' ') * 128
    return dict(query=qs + [short, stress, short],
                document=[docs[i]['text'] for i in sampled]
                + [short, long, stress, short, stress + short])


def binding(folder, panel):
    q, d = (encoded(folder, k, panel[k]) for k in ('query', 'document'))
    sae, _ = traverse(semantic(q), semantic(d))
    lex, _ = traverse(*lexical(panel['query'], panel['document']))
    return array_digest(sae, lex, sae + LEX * lex)


def sources():
    return [sha(Path(f)) for f in (__file__, l4_encode.__file__, l4_argkp.__file__,
                                  sys.modules['l4_score'].__file__)]


def parent(name, pin, phase):
    src = verify(ROOT / 'runs' / name, pin)
    info = json.loads((src / 'summary.json').read_text())
    check(info['phase'] == phase and info['sources'] == sources(), 'Wrong parent')
    return src, info, json.loads((src / 'witness.json').read_text())


def encode(out, phase, pins):
    import torch

    docs, items = data()
    phases = dict(first=[], reverse=['first'], bank=['first', 'reverse'], allq=['bank'])
    panel = inputs(phase, docs, items)
    earlier = []
    for name, pin, step in zip(pins[::2], pins[1::2], phases[phase], strict=True):
        earlier.append(parent(name, pin, step))
    if phase == 'bank':
        check(earlier[0][2] == earlier[1][2]
              and earlier[0][1]['score'] == earlier[1][1]['score'], 'Smoke drift')
    clock = time.monotonic()
    enc = Encoder()
    seen = {}
    for role, texts in panel.items():
        order = range(len(texts))
        if phase == 'reverse':
            order = reversed(order)
        block = []
        for j, i in enumerate(order):
            row, identity, witness = enc.row(role, texts[i], reserves=True)
            key = role + ':' + digest(texts[i])
            evidence = [identity, witness, array_digest(*row.values())]
            check(seen.setdefault(key, evidence) == evidence, 'Unstable row')
            if earlier and key in earlier[0][2]:
                check(earlier[0][2][key] == evidence, 'Replay drift')
            block.append(row)
            if len(block) == 256 or j == len(texts) - 1:
                if phase == 'reverse':
                    check(j < 256, 'Smoke exceeded block')
                    block.reverse()
                record(out, f'{role}-{j // 256:04d}', block)
                block.clear()
                print(role, j + 1, round(time.monotonic() - clock, 2))
    save(out / 'witness.json', seen)
    score = None
    if phase in ('first', 'reverse'):
        check(enc.counts['clipped'] >= 3 and enc.counts['duplicate'] >= 3, 'Stress')
        score = binding(out, panel)
        if earlier:
            check(earlier[0][2] == seen and earlier[0][1]['score'] == score, 'Order drift')
    elif phase == 'bank':
        probe = inputs('first', docs, items)
        for role, tail in (('query', 3), ('document', 5)):
            check(all(role + ':' + digest(t) in seen for t in probe[role][:-tail]),
                  'Missing stress overlap')
        score = binding(out, panel)
    else:
        check(all(k in seen for k in earlier[0][2] if k.startswith('query:')), 'Overlap')
        encoded(out, 'query', panel['query'])
    save(out / 'summary.json', dict(phase=phase, score=score, sources=sources(),
                                    counts=dict(enc.counts), torch=str(torch.__version__),
                                    numpy=np.__version__, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    import torch

    with torch.inference_mode():
        encode(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
