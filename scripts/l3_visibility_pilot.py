"""TRAIN-only token input preflight; no model, labels outside TRAIN, or scoring."""

from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

from l3_isolation import order_sha, write_private
from l3_isolation_replay import replay_graph
from l3_isolation_run import BINARY, reference
from l3_isolation_verify import PACKAGE, verify
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_graph_run import guard
from l3_t2_supply import FILES, body
from l3_t2_text import COLLECTION, source
from l3_visibility import CONTENT, ROLES, VIEWS, dual


CODE = Path(__file__).resolve().parent
STAGES = (32, 256, 4096)
REVISION = 'ef8016025bfd0ea10e44ee27c4038a5852b1018a'
TOKENIZER = ROOT.parent / 'L2/models/mSlideOn' / REVISION
PINS = {
    'config.json': '14fd2098b9adf0b6f0defc28d0d8042f34b84a3e5232ca1cd2ac698a3bd7c07d',
    'tokenizer_config.json': '5f2ee69f7e50922412aa35ea6137566f3483c869b5fb16e4e8dbb542f98932f5',
    'tokenizer.json': '33b6ce1724e107a3298219a322b4c963fcfcb9c8661bd1f30189bdd0d36c4669',
}
STUDENT = {
    'l2_screen.py': 'c209345083e3049ba2d85485b1f0030b28fe9a38b567c7b507c36db746a2ae87',
    'l2_sw_encode.py': '771662aa7018cdb4eab238d9cdcf1bd3d4404ef4f4fd6d27fb06adac9ecc2c27',
    'l2_antique_encode.py': 'd2ce8d54548ec3c06692140c50ac97ad2ca193efe7ddb733427ee0e91670508e',
}


def checked(path):
    require(path.resolve() == path and path.is_file(), 'Input path')
    return path.read_bytes()


def package(folder):
    return {p.name: sha(checked(p)) for p in folder.iterdir()}


def student_pins():
    code = ROOT.parent / 'L2/code/d8803'
    require(all(sha(checked(code / k)) == v for k, v in STUDENT.items()), 'Student code')
    require(all(sha(checked(TOKENIZER / k)) == v for k, v in PINS.items()), 'Tokenizer pin')


def tokenizer():
    import tokenizers
    import torch
    import transformers as hf

    require(hf.__version__ == '5.11.0' and not torch.cuda.is_initialized(), 'Runtime')
    student_pins()
    cfg = json.loads(checked(TOKENIZER / 'config.json'))['tokenizer_settings']
    tok = hf.AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True, trust_remote_code=False)
    tok.pad_token_id = tok.mask_token_id
    require(tok.is_fast and tok.padding_side == tok.truncation_side == 'right', 'Token sides')
    require((tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (2, 1, 4), 'Specials')
    for role, marker in ROLES.items():
        require(tok.convert_tokens_to_ids(cfg[role + '_prefix']) == marker, 'Role')
        samples = ['', 'a', 'long ' * 1500, '<mask> <eos>', 'e\u0301', '[D] a', '[Q] a', '<bos>',
                   '\u6f22\u5b57\u3001\uff1f', *['\u9577' * n for n in (508, 509, 510)]]
        raw, _ = dual(tok, samples, role, verify=True)
        require(list(map(len, raw[-3:])) == [508, 509, 510], 'Boundary witness')
    return tok, dict(transformers=hf.__version__, tokenizers=tokenizers.__version__, torch=torch.__version__)


def indices(total, count):
    require(0 < count <= total, 'Pilot size')
    return [(2 * i + 1) * total // (2 * count) for i in range(count)]


def selected(total):
    return {i for n in STAGES for i in indices(total, n)}


def topics(lines, rows, expected, wanted):
    """Use only original stripped questions in qrel insertion order, not normalized inventory text."""
    require(order_sha(rows) == expected, 'Query order')
    pos = {q: i for i, q in enumerate(rows)}
    found = {}
    for line in body(lines, 'qid\ttext'):
        q, sep, text = line.rstrip('\r\n').partition('\t')
        require(sep and q in pos, 'Topic')
        i = pos.pop(q)
        if i in wanted:
            found[i] = text.strip()
    require(not pos and found.keys() == wanted, 'Topic coverage')
    return found


def documents(lines, total, expected, pin, wanted):
    data, order = hashlib.sha256(), hashlib.sha256()
    header = next(lines, b'')
    require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
    data.update(header)
    found = {}
    count = 0
    for i, line in enumerate(lines):
        data.update(line)
        pid, sep, raw = line.partition(b'\t')
        require(sep and pid.isdigit(), 'Row')
        order.update(pid + b'\0')
        if i in wanted:
            found[i] = raw.decode('utf8').strip()
        count += 1
    require(count == total and found.keys() == wanted, 'Doc coverage')
    require(order.hexdigest() == expected and data.hexdigest() == pin, 'Corpus identity')
    return found


def receipt(folder, digest):
    require(folder.resolve() == folder and not (folder / 'failure.json').exists(), 'Producer path')
    raw = checked(folder / 'receipt.json')
    require(sha(raw) == digest == json.loads(checked(folder / 'done.json'))['sha256'], 'Producer digest')
    doc = json.loads(raw)
    lock = json.loads(checked(folder / 'lock.json'))
    require(lock and all(doc[k] == v for k, v in lock.items()), 'Lock mismatch')
    return doc


def producer(pin, hashes):
    folder = ROOT / 'results/i3002'
    doc = receipt(folder, pin)
    require(doc['run'] == 'i3002' and doc['stage'] == 'L3.0i', 'Producer run')
    require(0 < doc['cpu_seconds'] <= 3300 and 0 < doc['elapsed'] <= 3510
            and 0 < doc['maxrss_kib'] < 3 * 1024 ** 2, 'Producer resources')
    require(doc['code'] == package(ROOT / 'code/i3002') and doc['code'].items() <= hashes.items()
            and sha(encode(doc['code'])) == doc['package'] == PACKAGE, 'Producer code')
    require(sha(checked(ROOT / 'tmp/z3003/passages')) == doc['native'] == BINARY, 'Native')
    parent = reference(hashes)
    rows, ref = source()
    inputs = {k: v['sha256'] for k, v in ref['origins'].items()}
    require(doc['input_sha256'] == {**inputs, 'collection.tsv': COLLECTION}, 'Input hashes')
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path, 'Collection path')
    table = verify(folder, doc, parent, rows, path)
    require(len(table) == 2561685 and doc['states']['prefix']['supply'], 'Supply')
    proof, forest = replay_graph(folder, doc, rows, path, table)
    return rows, doc, path, proof, forest


def sample(pin, hashes, out):
    rows, doc, path, proof, forest = producer(pin, hashes)
    stored = write_private(out / 'query.bin', forest)
    require(stored['sha256'] == proof['sha256'] and stored['entries'] == proof['edges'], 'Query proof')
    sizes = dict(query=len(rows), document=doc['corpus']['count'])
    qfile = ROOT / 'cache/t2' / FILES['queries.train.tsv'][1]
    qdata = checked(qfile)
    require(sha(qdata) == doc['input_sha256']['queries.train.tsv'], 'Topics')
    lines = qdata.decode('utf8').split('\n')
    if lines and not lines[-1]:
        lines.pop()
    query = topics(lines, rows, doc['order']['queries'], selected(sizes['query']))
    with path.open('rb') as f:
        docs = documents(f, sizes['document'], doc['order']['documents'], COLLECTION,
                         selected(sizes['document']))
    meta = dict(replay=proof, sizes=sizes, order=doc['order'], hashes=doc['input_sha256'],
                roots=doc['files']['roots']['sha256'])
    return dict(query=query, document=docs), meta


def measure(tok, role, batch):
    counters = {v: Counter() for v in VIEWS}
    changed = 0
    start = time.process_time()
    for i in range(0, len(batch), 16):
        texts = batch[i:i + 16]
        both = dual(tok, texts, role, verify=True)
        changed += sum(a[:CONTENT] != b[:CONTENT] for a, b in zip(*both, strict=True))
        for name, items in zip(VIEWS, both, strict=True):
            require(len(items) == len(texts), 'Batch coverage')
            stats = counters[name]
            for ids in items:
                size = len(ids)
                stats['rows'] += 1
                stats['raw_tokens'] += size
                stats['max_tokens'] = max(size, stats['max_tokens'])
                stats['truncated'] += int(size > CONTENT)
                stats['lost_tokens'] += max(0, size - CONTENT)
                stats['empty_content'] += int(not ids)
    return dict(views=counters, changed=changed, cpu=time.process_time() - start)


def preflight(out, pin, hashes):
    begin = time.process_time()
    selected_rows, meta = sample(pin, hashes, out)
    verified = time.process_time() - begin
    print('Graph and sources verified', round(verified, 3), flush=True)
    tok, versions = tokenizer()
    results = {}
    for n in STAGES:
        item = {}
        for role in ROLES:
            batch = [selected_rows[role][i] for i in indices(meta['sizes'][role], n)]
            item[role] = measure(tok, role, batch)
        print('Matched both views per role', n, flush=True)
        results[str(n)] = item
    last = results[str(STAGES[-1])]
    cost = sum(last[role]['cpu'] * size / STAGES[-1] for role, size in meta['sizes'].items())
    require(not sys.modules['torch'].cuda.is_initialized(), 'GPU used')
    student_pins()
    require(receipt(ROOT / 'results/i3002', pin)['order'] == meta['order'], 'Changed parent')
    return dict(sample=meta, replay_cpu=verified, revision=REVISION, versions=versions, student=STUDENT,
                tokenizer=PINS, results=results, projected_cpu=cost, doubled_plus_readback=2 * cost + verified)


def main(run, expected, pin):
    require(re.fullmatch('h3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run path')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    require(os.environ.get('TOKENIZERS_PARALLELISM') == 'false'
            and os.environ.get('HF_HUB_OFFLINE') == '1', 'Environment')
    hashes = package(CODE)
    require(sha(encode(hashes)) == expected and re.fullmatch('[a-f0-9]{64}', pin), 'Identity')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CPU, (599, 600))
    with (ROOT / 'supply.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        out = ROOT / 'results' / run
        out.mkdir()
        try:
            start = time.monotonic()
            try:
                with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                    clearml = True
            except OSError:
                clearml = False
            base = dict(run=run, stage='L3.0h', start=time.time(), cpu=list(os.sched_getaffinity(0)),
                        pid=os.getpid(), python=sys.version.split()[0], offline=True, clearml_tcp=clearml,
                        code=hashes, package=expected, parent=pin)
            save(out / 'lock.json', base)
            result = preflight(out, pin, hashes)
            require(package(CODE) == hashes, 'Changed package')
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            elapsed = time.monotonic() - start
            require(rss <= 6 * 1024 ** 2 and elapsed < 900 and time.process_time() < 600, 'Budget')
            result.update(base, maxrss_kib=rss, elapsed=elapsed, cpu_seconds=time.process_time())
            digest = save(out / 'receipt.json', result)
            save(out / 'done.json', dict(sha256=digest))
            print('Done', run, digest, flush=True)
        except Exception as exc:
            error = dict(failed=time.time(), error=type(exc).__name__,
                         message=str(exc) if type(exc) is ValueError and len(str(exc)) < 32 else '')
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
