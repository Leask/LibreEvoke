"""Run the pinned L3.0s TRAIN census on Rio in an isolated CPU namespace."""

import contextlib
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time
import urllib.request
from urllib.parse import urlsplit

from l3_supply import isolate, parse, require, split


SOURCE_PIN = 'c6f84cd34a56cb11d468a95ecfdd924d1cba614c248e674c882f47788893de07'
CODE = Path(__file__).resolve().parent
ROOT = Path.home() / 'Working/LibEvoke/L3'
ORIGIN = 'https://huggingface.co/datasets/miracl/'


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    raw = encode(obj) + b'\n'
    with path.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha(raw)


def inputs():
    raw = (CODE / 'l3-0-inputs.json').read_bytes()
    require(sha(raw) == SOURCE_PIN, 'Inventory')
    spec = json.loads(raw)
    require(spec['origin'] == ORIGIN and list(spec['languages']) == ['th', 'te'], 'Origin')
    return spec['languages']


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        require(u.scheme == 'https' and u.port in (None, 443) and u.username is None
                and (u.hostname == 'huggingface.co' or u.hostname.endswith('.hf.co')
                     or u.hostname.endswith('.huggingface.co')), 'Redirect origin')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(src, item, dst=None):
    size, oid = item['bytes'], item['oid']
    digest = hashlib.sha256()
    check = digest
    if item['path'].endswith('train.tsv'):
        check = hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False)
    total = 0
    while block := src.read(1024 ** 2):
        total += len(block)
        require(total <= size, 'Too many bytes')
        digest.update(block)
        if check is not digest:
            check.update(block)
        if dst is not None:
            dst.write(block)
    require(total == size and check.hexdigest() == oid, 'File identity')
    return digest.hexdigest()


def acquire(folder, out, item):
    require(re.fullmatch('[a-f0-9]{40}|[a-f0-9]{64}', item['oid']), 'Object name')
    path = folder / item['oid']
    require(not path.is_symlink(), 'Cache link')
    cached = path.exists()
    if not cached:
        source = urllib.request.build_opener(Redirect())
        tmp = out / (item['oid'] + '.partial')
        with source.open(ORIGIN + item['path'], timeout=90) as src, tmp.open('xb') as f:
            require(src.status == 200 and src.url.startswith('https://'), 'HTTP')
            verify(src, item, f)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
        tmp.unlink()
    with path.open('rb') as src:
        digest = verify(src, item)
    return path, dict(oid=item['oid'], sha256=digest, bytes=item['bytes'], reused=cached)


def audit(out):
    cache = ROOT / 'cache' / 'miracl'
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(cache.resolve() == cache, 'Cache location')
    queries, docs, labels, roles, origins = {}, {}, {}, {}, {}
    for lang, spec in inputs().items():
        paths, files = [], []
        for j, item in enumerate(spec['files']):
            print('Verify', lang, j, flush=True)
            path, info = acquire(cache, out, item)
            paths.append(path)
            files.append(info)
        with contextlib.ExitStack() as stack:
            topics, grades = [stack.enter_context(p.open(encoding='utf8')) for p in paths[:2]]
            shards = [stack.enter_context(gzip.open(p)) for p in paths[2:]]
            q, d, y, meta = parse(lang, spec, topics, grades, shards)
        queries.update(q)
        docs.update(d)
        labels.update(y)
        roles[lang] = split(q)
        origins[lang] = dict(files=files, **meta)
        print('Parsed', lang, meta, flush=True)
    results, keep, joins = isolate(queries, docs, labels, roles)
    # IDs only, no held document lists in the fit artifact.
    artifact = dict(roles=roles, keep=[[q, ps] for q, ps in sorted(keep.items())])
    pin = save(out / 'roles.json', artifact)
    return dict(origins=origins, languages=results, joins=joins, roles_sha256=pin)


def main(run, expected):
    require(re.fullmatch('s3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 5 and sha(encode(hashes)) == expected, 'Code pin')
    os.umask(0o077)
    with (ROOT / 'supply.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = ROOT / 'results' / run
        out.mkdir()
        try:
            start = time.time()
            try:
                with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                    clearml_tcp = True
            except OSError:
                clearml_tcp = False
            base = dict(run=run, start=start, stage='L3.0s', package=expected, inputs=SOURCE_PIN,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit(out)
            usage = resource.getrusage(resource.RUSAGE_SELF)
            data.update(base, elapsed=time.time() - start, maxrss_kib=usage.ru_maxrss,
                        cpu_seconds=usage.ru_utime + usage.ru_stime)
            receipt = save(out / 'receipt.json', data)
            save(out / 'done.json', dict(sha256=receipt))
            print('Done', run, receipt, flush=True)
        except Exception as exc:
            error = dict(failed=time.time(), error=type(exc).__name__,
                         message=str(exc) if type(exc) is ValueError else '',
                         status=getattr(exc, 'code', None))
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
