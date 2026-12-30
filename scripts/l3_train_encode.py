"""Frozen mSlideOn corpus pilot. No reading roles, judgments, or query scores."""

from base64 import b64decode
from contextlib import closing
from itertools import islice
from pathlib import Path
import json
import time

import numpy as np
import torch

from l3_coupled_probe import MULTI, SOURCE, digest, load_model
from l3_supply import require
from l3_supply_run import ROOT, save
from l3_t2_text import COLLECTION, LENGTH
from l3_train_corpus import BLOCK, TOTAL, bind, document_codes, persist, reuse
from l3_train_features import SOURCE_PIN, batch, prefix, source
from l3_visibility import ROLES, payload, raw_inputs, witness
from l3_visibility_run import records


PIN = '5a1a347c68e71a794b53bf3979b0955a8d10d5b1231534b7cf4132e87e3aa9ee'
ORDER = '5087e82dea0acdffd6e2c676422eb6de7d0acde6c1e93c18c3f8180f29ac2e88'
BATCH = '308a02f5c0052114ffa6d7d58e4708f5996502c771f1604ba94e7678ac7bb32f'


def terminal(run, pin):
    base = ROOT / 'results' / run
    log = ROOT / 'logs' / run
    status = json.loads(log.with_suffix('.exit.json').read_bytes())
    require(digest(base / 'receipt.json') == pin
            and json.loads((base / 'done.json').read_bytes()) == {'sha256': pin}
            and not (base / 'failure.json').exists()
            and status['code'] == 0 and not status['cause']
            and digest(log.with_suffix('.log')) == status['log_sha256'], 'Parent terminal')
    return base, json.loads((base / 'receipt.json').read_bytes())['result']


def existing():
    terminal('ta3103', SOURCE_PIN)
    path, meta = terminal('tb3101', PIN)
    require(meta['draw'] == SOURCE_PIN and meta['model'] == MULTI
            and meta['source'] == SOURCE, 'Parent encoder')
    rows = json.loads(prefix('inputs', 256))
    cache = {}
    for a, b in ((0, 32), (32, 256)):
        block = path / f'block-{a}-{b}.npz'
        require(digest(block) == meta['files'][block.name], 'Parent block')
        with np.load(block, allow_pickle=False) as parts:
            k, v = parts['dk'], parts['dw']
        require(k.shape == v.shape == (b - a, 5, 192), 'Parent shape')
        for i, (raw, _) in enumerate(rows[a:b]):
            for token, keys, vals in zip(raw[1:], k[i], v[i], strict=True):
                reuse(cache, b64decode(token, validate=True), keys, vals)
    require(len(cache) == 1280, 'Ambiguous parent binding')
    return cache


def census():
    _, meta = source()
    path = ROOT / 'cache/t2' / COLLECTION
    require(meta['order']['documents'] == ORDER and path.stat().st_size == LENGTH
            and meta['sources']['collection.tsv'] == COLLECTION, 'Document source')
    require(not list(records(path, 0, TOTAL, COLLECTION, ORDER, wanted=set())), 'Digest')
    return path


def marked(tok, texts, cache, start):
    tokens = []
    for offset in range(0, len(texts), 16):
        part = texts[offset:offset + 16]
        raw = raw_inputs(tok, part)
        require(len(raw) == len(part) and all(raw), 'Empty document')
        codes = [payload(x, 'document') for x in raw]
        if start + offset < 32 or any(t in cache for t in codes):
            witness(tok, part, 'document', raw)
        tokens.extend(codes)
    return tokens


def setup():
    require(digest(Path(__file__).with_name('l3_train_features.py')) == BATCH,
            'Encoder implementation')
    require(torch.cuda.mem_get_info()[0] > 21 * 2 ** 30, 'GPU availability')
    torch.manual_seed(31011)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load_model(ROOT.parent)
    tag = model.config.tokenizer_settings['document_prefix']
    require(tok.convert_tokens_to_ids(tag) == ROLES['document']
            and not model.settings['prompts']['document']
            and model.settings.get('document_max_active_dims') is None, 'Document role')
    return model.cuda(), tok


def produce(out, start, tokens, cache, predict):
    data, fresh = document_codes(tokens, cache, predict)
    path = out / f'rows-{start:07d}.npz'
    mark = persist(path, data, start, len(tokens))
    summary = dict(start=start, count=len(tokens), fresh=fresh, tokens=bind(tokens),
                   reused=sum(t in cache for t in tokens), postings=len(data['keys']),
                   sha256=mark, bytes=path.stat().st_size)
    save(path.with_suffix('.json'), summary)
    return summary


@torch.no_grad()
def pilot(out):
    path, cache = census(), existing()
    model, tok = setup()
    device = torch.empty(0, device='cuda')
    torch.cuda.synchronize()
    started = time.monotonic()
    rows = records(path, 0, TOTAL, COLLECTION, ORDER)
    with closing(rows):
        texts = [text for _, text in islice(rows, BLOCK)]
    require(len(texts) == BLOCK, 'Pilot length')
    tokens = marked(tok, texts, cache, 0)
    shard = produce(out, 0, tokens, cache, lambda x: batch(model, 'document', x, device))
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated()
    require(peak < 20 * 2 ** 30 and census() == path, 'GPU or source drift')
    return dict(model=MULTI, source=SOURCE, corpus=COLLECTION, order=ORDER, parent=PIN,
                shard=shard, seconds=elapsed, peak_cuda=peak,
                projected_hours=elapsed * TOTAL / BLOCK * 1.35 / 3600,
                projected_bytes=shard['bytes'] * TOTAL / BLOCK)
