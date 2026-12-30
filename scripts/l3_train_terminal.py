"""Accept the original L3.3 stream, or fail closed. No scoring or role files."""

from io import BytesIO
from itertools import islice
import json
import os
import re

import numpy as np

from l3_lex_verify import corpus_order, load, raw, terminal as lexical_terminal
from l3_stream import Semantic
from l3_stream_audit import Fingerprint, verify
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_corpus import BLOCK, TOTAL
from l3_train_replay import Replay, marked


LEXICAL = '6c09213a350b95e144d2e92ff5e8c87e99709d90d47cc8db3374b2b00896539e'
CENSUS = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'
PILOT = '8986aa6a47c63bc145dc730bc5627d3614fc2d7c812a8b2c37fa8af3e71ee309'
PILOT_EXIT = 'df897abe9eafb795e5c62580713999d8e27988ebe6a9ac8b0c0fa68f574b35e6'
LOCKS = {
    'td3301': '55e9ba369a8eb12501dea7a60762671857f2883343e68dae43afc2521561ff49',
    'te3301': 'c3b900ce64fdf26f4ab2631505ecf554a983bd8b560e79971fc897db17b56b00',
}
IDENTITY = {
    'model': 'ef8016025bfd0ea10e44ee27c4038a5852b1018a',
    'source': '0714f95b146a0f68405311281399674397c1801fd26d639c5d807a90105ac1f3',
    'parent': '5a1a347c68e71a794b53bf3979b0955a8d10d5b1231534b7cf4132e87e3aa9ee',
    'order': '5087e82dea0acdffd6e2c676422eb6de7d0acde6c1e93c18c3f8180f29ac2e88',
    'corpus': '07b84e543e9ba696124a727c00629d5bce586631648c436c98dd6e9b146da212',
}


def files(folder):
    require(folder.resolve() == folder and folder.is_dir(), 'Directory')
    return {p.name: sha(raw(p)) for p in folder.iterdir()}


def terminal(root, run, pin, exit_pin):
    """Run under both consumer locks, with externally pinned terminal records."""
    require(run in LOCKS, 'Run')
    pilot = run == 'td3301'
    stage, tests, cpu, wall = (('L3.3 pilot', 6, 900, 1200) if pilot
                               else ('L3.3 corpus', 8, 129000, 129000))
    base = root / 'results' / run
    logs = root / 'logs'
    require(not any(os.path.lexists(p) for p in (
        base / 'failure.json', logs / (run + '.stop'))), 'Stopped producer')
    lock = raw(base / 'lock.json')
    record = raw(base / 'receipt.json')
    status = raw(logs / (run + '.exit.json'))
    require(sha(lock) == LOCKS[run] and sha(record) == pin and sha(status) == exit_pin
            and raw(base / 'done.json') == encode(dict(sha256=pin)) + b'\n', 'Terminal pin')
    start, doc, end = map(json.loads, (lock, record, status))
    require(all(doc[k] == v for k, v in start.items())
            and doc['run'] == run and doc['stage'] == stage and doc['tests'] == tests
            and doc['code'] == files(root / 'code' / run)
            and sha(encode(doc['code'])) == doc['package'], 'Package')
    require(set(doc['parent_packages']) == {'f3001', 'tf3001'}, 'Sources')
    for name, value in doc['parent_packages'].items():
        require(sha(encode(files(root / 'code' / name))) == value, 'Producer ancestry')
    log = raw(logs / (run + '.log'))
    lines = log.splitlines()
    header = json.loads(lines[0])
    require(end['code'] == 0 and end['cause'] is None and end['run'] == run
            and end['package'] == doc['package'] and end['pid'] == doc['pid']
            and [end['cpu']] == doc['cpu'] and end['log_sha256'] == sha(log)
            and all(header[k] == end[k] for k in ('run', 'start', 'cpu', 'package'))
            and lines[-2:] == [f'Done {run} {pin}'.encode(), b'Exit 0'], 'Supervisor')
    result = doc['result']
    require(end['start'] <= doc['start'] < end['end']
            and 0 < end['end'] - end['start'] <= wall
            and 0 < doc['elapsed'] < wall and 0 < doc['cpu_seconds'] < cpu
            and 0 < doc['peak_kib'] < 10 * 2 ** 20
            and 0 < result['peak_cuda'] < 20 * 2 ** 30, 'Producer limits')
    require(all(result[k] == v for k, v in IDENTITY.items()), 'Source identity')
    return result


def inventory(base, starts):
    expected = {'lock.json', 'done.json', 'receipt.json'}
    expected.update(f'rows-{s:07d}.{ext}' for s in starts for ext in ('npz', 'json'))
    require({p.name for p in base.iterdir()} == expected, 'File inventory')


def shard(base, start, size, mark):
    path = base / f'rows-{start:07d}.npz'
    data = raw(path.with_suffix('.json'))
    side = json.loads(data)
    require(sha(data) == mark and data == encode(side) + b'\n', 'Manifest')
    names = {'start', 'count', 'postings', 'bytes', 'fresh', 'reused'}
    require(set(side) == names | {'tokens', 'sha256'}
            and all(type(side[k]) is int and side[k] >= 0 for k in names)
            and side['start'] == start and side['count'] == size
            and size <= side['postings'] <= size * 192
            and side['fresh'] + side['reused'] <= size, 'Block position')
    blob = raw(path)
    require(len(blob) == side['bytes'] and sha(blob) == side['sha256'], 'Block checksum')
    with np.load(BytesIO(blob), allow_pickle=False) as f:
        require(f.files == ['ptr', 'keys', 'weights'], 'Block fields')
        ptr, keys, half = f['ptr'], f['keys'], f['weights']
    require(ptr.dtype.str == '<i4' and keys.dtype.str == '<u2'
            and half.dtype.str == '<f2' and keys.ndim == half.ndim == ptr.ndim == 1,
            'Block format')
    return side, ptr, keys, half


def assemble(results, pilot, result, tokens, replay, census, guard):
    n = result['docs']
    starts = range(0, n, BLOCK)
    marks = result['manifests']
    require(len(starts) == len(marks) and sha(encode(marks)) == result['stream']
            and all(re.fullmatch('[0-9a-f]{64}', x) for x in marks)
            and result['pilot'] == PILOT and n > BLOCK, 'Stream')
    first, rest = results / 'td3301', results / 'te3301'
    inventory(first, starts[:1])
    inventory(rest, starts[1:])
    original = Fingerprint()

    def stream():
        total = 0
        for i, mark in enumerate(marks):
            guard()
            a = starts[i]
            size = min(BLOCK, n - a)
            side, ptr, keys, half = shard(rest if a else first, a, size, mark)
            require(a or side == pilot['shard'], 'Pilot ownership')
            replay.accept(side, list(islice(tokens, size)), ptr, keys, half)
            original.update(np.diff(ptr), keys, half)
            total += side['bytes']
            yield a, ptr, keys, half
        # Force records() to finish, including its trailing corpus/order checks.
        require(not list(islice(tokens, 1)) and total == result['bytes'] < 3 * 2 ** 30,
                'Stream completion')

    index = Semantic(stream(), n, order=result['order'])
    stats = replay.finish(census, result)
    require(np.array_equal(replay.df, original.df), 'Posting frequencies')
    replay.first.clear()
    tiles = verify(index, original, guard)
    return dict(replay=stats, tiles=tiles, order=index.order, stream=result['stream'])


def projection(blob, pin):
    """A separate custodian exports sorted documents; no group or question keys."""
    from l3_train_replay import prior_codes

    require(sha(blob) == pin, 'Projection pin')
    with np.load(BytesIO(blob), allow_pickle=False) as f:
        require(f.files == ['parent', 'ptr', 'ids', 'keys', 'weights']
                and f['parent'].item() == IDENTITY['parent'], 'Projection provenance')
        ptr, ids = f['ptr'], f['ids']
        require(ptr.dtype.str == '<i4' and ptr.shape == (1281,)
                and ids.dtype.str == '<u4' and ids.ndim == 1
                and ptr[0] == 0 and ptr[-1] == len(ids)
                and (ptr[1:] > ptr[:-1]).all(), 'Token spans')
        tokens = [ids[i:j].tobytes() for i, j in zip(ptr[:-1], ptr[1:], strict=True)]
        require(tokens == sorted(tokens), 'Projection ordering')
        return prior_codes(tokens, f['keys'], f['weights'])


def audit(root, pin, exit_pin, projected, projection_pin, guard):
    """Called only by a CPU supervisor after obtaining both original locks."""
    from l3_visibility_pilot import tokenizer
    from l3_visibility_run import records

    guard()
    pilot = terminal(root, 'td3301', PILOT, PILOT_EXIT)
    full = terminal(root, 'te3301', pin, exit_pin)
    require(full['docs'] == TOTAL and full['restored'] == 1280, 'Full corpus')
    results = root / 'results'
    parent = results / 'f3001'
    data = raw(parent / 'receipt.json')
    require(sha(data) == CENSUS and not os.path.lexists(parent / 'failure.json')
            and json.loads(raw(parent / 'done.json')) == dict(sha256=CENSUS),
            'Census pin')
    census = json.loads(data)
    order, source = full['order'], full['corpus']
    path = root / 'cache/t2' / source
    tf = results / 'tf3001'
    lexical = lexical_terminal(tf, LEXICAL)
    require(lexical['census'] == CENSUS and lexical['inputs']['rows'] == TOTAL
            and census['order']['documents'] == order
            and census['input_sha256']['collection.tsv'] == source
            and corpus_order(path, lexical['inputs']) == order, 'Corpus join')
    guard()
    # Load all columns and independently reconstruct every row length, then
    # release their mappings before building the in-memory semantic tiles.
    post, lengths, keys = load(tf, LEXICAL, source=source, order=order)
    counts = dict(postings=int(post.nnz), empty=int(np.count_nonzero(lengths == 0)),
                  terms=len(keys), rows=len(lengths))
    del post, lengths, keys
    guard()
    cache = projection(projected, projection_pin)
    tok, versions = tokenizer()
    require(versions == census['versions'], 'Tokenizer environment')
    replay = Replay(cache)
    documents = records(path, 0, TOTAL, source, order)
    tokens = marked(tok, documents, cache, replay.stats)
    details = assemble(results, pilot, full, tokens, replay, census['document']['stats']['student'],
                       guard)
    guard()
    require(terminal(root, 'td3301', PILOT, PILOT_EXIT) == pilot
            and terminal(root, 'te3301', pin, exit_pin) == full
            and lexical_terminal(tf, LEXICAL) == lexical, 'Terminal drift')
    return dict(**details, lexical=counts, lexical_pin=LEXICAL, pilot=PILOT, extension=pin,
                exit_pin=exit_pin, projection=projection_pin, scored=False)
