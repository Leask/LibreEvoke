"""Replay every old input, then extend the frozen D192 stream once."""

from io import BytesIO
import os
import time

import numpy as np
import torch

import l3_train_extend as base
import l3_train_lineage as chain
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_projection import extract
from l3_train_replay import Replay, prior_codes
from l3_train_terminal import IDENTITY, shard
from l3_visibility_pilot import tokenizer


def prior(root):
    # Private in-process projection from pinned ta/tb inputs, not tx approval.
    blob = extract(root)
    with np.load(BytesIO(blob), allow_pickle=False) as x:
        ptr, ids, keys, weights = (x[k] for k in ('ptr', 'ids', 'keys', 'weights'))
    tokens = [ids[a:b].tobytes() for a, b in zip(ptr[:-1], ptr[1:], strict=True)]
    small = prior_codes(tokens, keys, weights)
    cache = dict(zip(tokens, zip(keys, weights, strict=True), strict=True))
    require(len(cache) == len(small) == 1280, 'Prior capacity')
    return cache, small, sha(blob)


def sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def reconcile(results, parts, marks):
    require(len(parts) == len(marks) <= len(chain.STARTS), 'Manifest length')
    for i, (part, mark) in enumerate(zip(parts, marks, strict=True)):
        start = chain.STARTS[i]
        actual = base.review(results / chain.owner(i), part, start,
                             min(chain.BLOCK, chain.TOTAL - start))
        require(mark == actual, 'Changed block')


def replay_prefix(results, rows, cache, replay, tok, seen, marks, watch):
    parts = []
    require(len(marks) == chain.CUT, 'Missing prefix')
    for i, mark in enumerate(marks):
        watch()
        start, texts = next(rows)
        require(start == chain.STARTS[i] and len(texts) == chain.BLOCK, 'Prefix position')
        folder = results / chain.owner(i)
        side, ptr, keys, weights = shard(folder, start, chain.BLOCK, mark)
        tokens = base.marked(tok, texts, cache, start)
        replay.accept(side, tokens, ptr, keys, weights)
        parts.append(side)
        if not i or (i + 1) % 32 == 0 or i + 1 == chain.CUT:
            print('Replayed', start + len(texts), 'prior', len(replay.restored),
                  'support_drift', replay.stats['support_drift'],
                  'amplitude_drift', replay.stats['amplitude_drift'], flush=True)
    chain.check_prefix(parts, marks, seen)
    reconcile(results, parts, marks)
    return parts


def suffix(out, rows, cache, replay, parts, marks, load, peak):
    chain.inventory(out, ())
    require(len(parts) == len(marks) == chain.CUT, 'Prefix length')
    total = sum(x['bytes'] for x in parts)
    started = time.monotonic()
    tok, predict = load()
    for start, texts in rows:
        index = len(parts)
        require(chain.owner(index) == chain.RUN and start == chain.STARTS[index]
                and len(texts) == min(chain.BLOCK, chain.TOTAL - start), 'Suffix position')
        tokens = base.marked(tok, texts, cache, start)
        part = base.produce(out, start, tokens, cache, predict)
        mark = sha(encode(part) + b'\n')
        side, ptr, keys, weights = shard(out, start, len(tokens), mark)
        replay.accept(side, tokens, ptr, keys, weights)
        sync(out)
        total += part['bytes']
        require(total < base.LIMIT and peak() < 20 * 2 ** 30, 'Encoder budget')
        parts.append(side)
        marks.append(mark)
        if index == chain.CUT or (index + 1) % 8 == 0 or start + len(texts) == chain.TOTAL:
            print('Verified', start + len(texts), 'prior', len(replay.restored),
                  'elapsed', round(time.monotonic() - started, 2), 'bytes', total,
                  'peak_cuda', peak(), flush=True)
    require(len(parts) == len(marks) == len(chain.STARTS)
            and replay.restored == cache.keys()
            and replay.stats['rows'] == chain.TOTAL, 'Incomplete coverage')
    chain.inventory(out, chain.STARTS[chain.CUT:])
    reconcile(out.parent, parts, marks)


@torch.no_grad()
def resume(out, idle, watch):
    root = out.parent.parent
    require(out == root / 'results' / chain.RUN, 'Destination')
    started = time.monotonic()
    seen, old = chain.ancestry(root)
    path = base.census()
    cache, compact, stamp = prior(root)
    require(stamp == '616c605025098148063dc85d85dc242857f8bb14b37e268ad73f286ef3bc81d6',
            'CPU preflight document projection')
    replay = Replay(compact)
    tok, _ = tokenizer()
    rows = base.blocks(base.records(path, 0, base.TOTAL, base.COLLECTION, base.ORDER))
    parts = replay_prefix(out.parent, rows, cache, replay, tok, seen, old, watch)
    require(not torch.cuda.is_initialized() and chain.ancestry(root) == (seen, old),
            'Pre-CUDA identity')
    seconds = time.monotonic() - started
    print('Prefix verified', len(old), 'CPU wall', round(seconds, 2), flush=True)

    def load():
        idle()
        watch()
        model, actual = base.setup()
        device = torch.empty(0, device='cuda')

        def predict(batch):
            watch()
            return base.batch(model, 'document', batch, device)

        return actual, predict

    marks = list(old)
    peak = torch.cuda.max_memory_allocated
    suffix(out, rows, cache, replay, parts, marks, load, peak)
    require(chain.ancestry(root) == (seen, old) and base.census() == path
            and prior(root)[2] == stamp, 'Source drift')
    first = chain.STARTS[chain.CUT]
    stats = replay.stats
    recovery = dict(evidence=chain.EVIDENCE, prefix=seen['all'], first=first,
                    prefix_seconds=seconds, suffix_rows=chain.TOTAL - first,
                    suffix_shards=len(parts) - chain.CUT, prior=stamp,
                    suffix_encoded=stats['fresh'] - seen['stats']['fresh'],
                    suffix_reused=stats['reused'] - seen['stats']['reused'],
                    charged=chain.CHARGED, cap=chain.LIMIT,
                    support_drift=stats['support_drift'],
                    amplitude_drift=stats['amplitude_drift'])
    return dict(**IDENTITY, pilot=base.PILOT, docs=chain.TOTAL,
                restored=len(replay.restored), peak_cuda=peak(),
                postings=sum(x['postings'] for x in parts),
                bytes=sum(x['bytes'] for x in parts),
                encoded=stats['fresh'], reused=stats['reused'],
                manifests=marks, stream=sha(encode(marks)), recovery=recovery)
