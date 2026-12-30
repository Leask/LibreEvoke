"""TRAIN-only Perspectrum. Three requests share one claim, not three votes."""

import json
from pathlib import Path
import sys

from l4_encode import Encoder, array_digest, record
from l4_kp_encode import binding
from l4_run import ROOT, check, save, sha, verify
from l4_wikiqa import digest

SUPPLY = '3105e2b342f3b7b789b887c41f52bc26f914b40cedc180b163231e1b54ac95ef'
PROMPTS = ('supporting', 'opposing', 'on both sides of')


def request(side, claim):
    return f'Find arguments {PROMPTS[side]} this claim: {claim}'


def questions(claims):
    rows = []
    for item in claims:
        a, b = item['sides']
        for side, (high, low) in enumerate(((a, b), (b, a), (sorted(a + b), []))):
            rows.append(dict(query=request(side, item['claim']), group=item['group'],
                             dev=item['dev'], side=side, positive=high, negative=low))
    return rows


def data():
    src = verify(ROOT / 'runs/j07', SUPPLY)
    docs, claims = [json.loads((src / f'{key}.json').read_text()) for key in ('docs', 'claims')]
    fit = {c['group'] for c in claims if not c['dev']}
    check(len(docs) == 2404 and len(fit) == 48 and len(claims) == 80, 'Supply')
    return [dict(d, fit=d['group'] in fit) for d in docs], questions(claims)


def texts(docs, rows, smoke):
    q = [r['query'] for r in rows]
    d = [item['text'] for item in docs]
    if not smoke:
        return dict(query=q, document=d)
    check(all(not r['dev'] for r in rows[:32]), 'Non-training probe')
    sample = sorted({i for r in rows[:32] for i in r['positive']})
    check(all(docs[i]['fit'] for i in sample), 'Held document')
    short = min((d[i] for i in sample), key=len)
    stress = (max((d[i] for i in sample), key=len) + ' ') * 128
    return dict(query=q[:32] + [short, stress, short],
                document=[d[i] for i in sample] + [short, stress, short, stress + short])


def parent(name, pin, phase):
    src = verify(ROOT / 'runs' / name, pin)
    meta = json.loads((src / 'summary.json').read_text())
    check(meta['phase'] == phase and meta['source'] == sha(Path(__file__)), 'Encoder')
    return src, meta['score'], json.loads((src / 'witness.json').read_text())


def main(out, phase, *pins):
    import torch

    smoke = phase != 'bank'
    required = dict(first=[], reverse=['first'], bank=['first', 'reverse'])[phase]
    prev = [parent(n, h, s) for n, h, s in zip(pins[::2], pins[1::2], required, strict=True)]
    if not smoke:
        check(prev[0][1:] == prev[1][1:], 'Smoke disagreement')
    docs, rows = data()
    panel = texts(docs, rows, smoke)
    seen, enc = {}, Encoder()
    for role, strings in panel.items():
        for start in range(0, len(strings), 256):
            block = []
            batch = strings[start:start + 256]
            for t in reversed(batch) if phase == 'reverse' else batch:
                row, identity, witness = enc.row(role, t, reserves=True)
                key = role + ':' + digest(t)
                proof = [identity, witness, array_digest(*row.values())]
                check(seen.setdefault(key, proof) == proof, 'Unstable encoding')
                if prev and key in prev[0][2]:
                    check(prev[0][2][key] == proof, 'Replay drift')
                block.append(row)
            if phase == 'reverse':
                check(len(strings) <= 256, 'Smoke size')
                block.reverse()
            record(out, f'{role}-{start // 256:04d}', block)
            print(role, start + len(block))
    save(out / 'witness.json', seen)
    score = binding(out, panel)
    if smoke:
        check(enc.counts['clipped'] >= 3 and enc.counts['duplicate'] >= 3, 'Stress')
        if prev:
            check(prev[0][1:] == (score, seen), 'Inverse replay')
    else:
        check(not enc.counts['clipped'], 'Real truncation')
        for role, batch in texts(docs, rows, True).items():
            tail = 3 if role == 'query' else 4
            check(all(role + ':' + digest(t) in seen for t in batch[:-tail]), 'Coverage')
    save(out / 'summary.json', dict(phase=phase, score=score, source=sha(Path(__file__)),
                                    counts=dict(enc.counts), peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    import torch

    with torch.inference_mode():
        main(Path(sys.argv[1]), *sys.argv[2:])
