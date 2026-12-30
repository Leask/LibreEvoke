"""In-memory natural contrast probe. No model fitting or corpus export."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from l3_coupled_probe import MULTI, SOURCE
from l3_query_origin import load
from l3_supply import require
from l3_support import ALPHA, evaluate
from l3_support_census import (
    SHA, check, digest, groups, order, raw, records, select,
)
from l3_train_features import batch
from l3_visibility import CONTENT, payload, raw_inputs, witness


BANK = 'f78ba145a8995b85c623241540c32e7175a4b28b30b30e7403f36cd188be5d8e'
STAGES = (32, 256, 629)


def bank():
    buf = raw()
    source, _ = groups(records(buf))
    available, triples = select(source, 2, 'tf')
    require(available == 710 and len(triples) == 629 and digest(triples) == BANK, 'Bank')
    check(records(buf), {(2, 'tf'): triples})
    return triples


def capture(model, tok, basis, role, texts):
    input_hash = sha256()
    same = set()
    keys, weights = [], []
    for start in range(0, len(texts), 8):
        block = texts[start:start + 8]
        ids = raw_inputs(tok, block)
        require(all(0 < len(x) <= CONTENT for x in ids), 'Truncation')
        witness(tok, block, role, ids)
        items = [payload(x, role) for x in ids]
        for item in items:
            same.add(sha256(item).digest())
            input_hash.update(sha256(item).digest())
        features = batch(model, role, items, basis)
        keys.append(features['keys'])
        weights.append(features['weights'])
    return (np.concatenate(keys), np.concatenate(weights)), dict(
        aliases=len(texts) - len(same), digest=input_hash.hexdigest())


def entities(triples):
    docs = []
    restore = []
    for _, good, bad in triples:
        base = len(docs)
        pair = sorted((good, bad), key=order)
        docs.extend(pair)
        restore.extend((base + pair.index(good), base + pair.index(bad)))
    return [q for q, _, _ in triples], docs, restore


def stage_inputs(query, docs, size):
    return tuple(x[:size] for x in query), tuple(x[:size * 2] for x in docs)


def fingerprints(query, docs):
    return [sha256(x.tobytes()).hexdigest() for x in (*query, *docs)]


def collect(folder, source, n):
    import torch

    start = time.monotonic()
    require(n in STAGES, 'Stage')
    versions = {k: version(k) for k in
                ('torch', 'transformers', 'tokenizers', 'numpy', 'scipy', 'pyarrow')}
    require(versions['torch'] == '2.9.1' and versions['transformers'] == '5.11.0'
            and versions['tokenizers'] == '0.22.2'
            and versions['pyarrow'] == '22.0.0', 'Runtime')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(32121)
    triples = bank()[:n]
    questions, documents, index = entities(triples)
    model, tok = load(folder, source)
    with torch.inference_mode():
        basis = torch.nn.functional.normalize(model.head.W_enc.T @ model.head.lift.weight, dim=1)
        q, iq = capture(model, tok, basis, 'query', questions)
        interleaved, idoc = capture(model, tok, basis, 'document', documents)
    d = tuple(x[index] for x in interleaved)
    prefixes = {str(m): fingerprints(*stage_inputs(q, d, m)) for m in STAGES if m <= n}
    result = evaluate(triples, q, d)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        rss *= 1024
    elapsed = time.monotonic() - start
    require(elapsed < 420 and rss < 6 * 2 ** 30, 'Resource envelope')
    summary = dict(revision=MULTI, source=SOURCE, bank=BANK, train=SHA, alpha=ALPHA,
                q_input=iq, d_input=idoc, prefixes=prefixes, result=result,
                versions=versions, elapsed_s=elapsed, peak_bytes=rss)
    return summary, q, d


def main(folder, source, n):
    return collect(folder, source, n)[0]


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])),
                     sort_keys=True, allow_nan=False))
