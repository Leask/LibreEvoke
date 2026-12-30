"""CPU-only materialization of TRAIN isolation groups. No fold assignments."""

from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

from l3_isolation import (
    BLOCKS, VIEWS, Components, Edges, aliases, attachment, blocks, indexed,
    load_roots, order_sha, readout, subset, write_private,
)
from l3_passage import Apply, decision, join, normalized
from l3_passage_run import GIB, PARENT, combined, cpu, inputs
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_graph import summaries
from l3_t2_graph_run import guard
from l3_t2_supply import FILES
from l3_t2_text import inventory, stream


CODE = Path(__file__).resolve().parent
REFERENCE = '1d1c47aecc9829b7915ecc2464d2aecb4bda926d8ee3f0ab053d81a0646b9d6b'
BINARY = '82de30117f80d36550df28ed5d9be75e57ab45840299b3a1d28801d6caed22f6'
COUNTERS = ('documents', 'empty', 'postings', 'probes', 'by_size', 'checks',
            'pairs', 'edge_sha256', 'near_grades', 'joined', 'stages')


def reference(hashes):
    folder = ROOT / 'results/z3003'
    data = (folder / 'receipt.json').read_bytes()
    require(sha(data) == REFERENCE == json.loads((folder / 'done.json').read_bytes())['sha256']
            and not (folder / 'failure.json').exists(), 'Parent receipt')
    z = json.loads(data)
    require(z['code'].items() <= hashes.items() and z['parent'] == PARENT and z['native'] == BINARY,
            'Parent pins')
    require(z['views']['prefix']['stages']['clean_triple']['groups'] >= 5000, 'Supply gate')
    return z


def budget():
    require(combined() < 3298, 'Budget')
    left = int(3299 - cpu(resource.RUSAGE_CHILDREN))
    resource.setrlimit(resource.RLIMIT_CPU, (left, 3300))


def process(binary, view, block, labels, pids, path, bucket, pilot=False, apply=None):
    positions = subset(labels, block, 512 if pilot else None)
    ids = [pids[i] for i in positions]
    require(0 < len(ids) <= 1554600, 'Block length')
    pairs = set()

    def accept(i, j):
        pairs.add((positions[i] << 32) | positions[j])
        require(len(pairs) <= 1000000, 'Edge cap')
        if apply is not None:
            apply(i, j)

    budget()
    guard()
    cap = GIB // 2 - 1 if pilot else 8 * GIB
    command = ['prlimit', '--as=' + str(cap), '--cpu=' + str(int(3299 - combined())), '--', binary]
    result = join(command, len(ids), normalized(path, ids, view), accept, len(ids) if pilot else 0)
    budget()
    require(result['child_peak_kib'] * 1024 <= cap and result['pairs'] == len(pairs), 'Join limits')
    bucket.insert(block, pairs)
    print('Pilot' if pilot else 'Full', view, block, len(pairs), 'CPU', round(combined(), 2), flush=True)
    return result, pairs


def pilots(binary, labels, pids, path):
    logs = {}
    for view in VIEWS:
        edges = Edges(labels)
        logs[view] = {}
        for block in BLOCKS:
            item, _ = process(binary, view, block, labels, pids, path, edges, pilot=True)
            require(item['documents'] == 1024 and item['pairs'] == item['oracle_pairs'], 'Pilot')
            logs[view][block] = item
        edges.finish()
    return logs


def replay(result, parent):
    require(all(result[k] == parent[k] for k in COUNTERS), 'AB replay')


def audit(binary, hashes, out):
    guard()
    z = reference(hashes)
    rows, path, judged, owners, extra, links, groups, origins = inputs(hashes)
    require(origins == z['input_sha256'] and summaries(links, groups) == z['before'], 'x3001 replay')
    with path.open(encoding='utf8', newline='\n') as f:
        docs, stats = inventory(f, 2303643)
    pids = list(docs)
    labels = blocks(pids, owners)
    require([p for i, p in enumerate(pids) if labels[i] != 'C'] == judged, 'AB order')
    exact = aliases(docs, labels)
    del docs
    graph = Components(rows, pids, owners, links)
    cohorts = indexed(rows, groups)
    require(summaries(graph, cohorts) == z['before'], 'Initial components')
    pilot = pilots(binary, labels, pids, path)
    buckets = {v: Edges(labels) for v in VIEWS}
    views = {v: {} for v in VIEWS}
    for v in VIEWS:
        edge = Apply(rows, judged, owners, extra, links)
        item, pairs = process(binary, v, 'AB', labels, pids, path, buckets[v], apply=edge)
        item.update(joined=edge.joined, near_grades=edge.result(), stages=summaries(links, groups))
        replay(item, z['views'][v])
        require(graph.join(pairs) == edge.joined and summaries(graph, cohorts) == item['stages'],
                'AB graph')
        views[v]['AB'] = item
    del edge, pairs, links, extra
    initial = readout(graph, cohorts)
    states = {'judged': initial}
    previous = initial
    edge_lists = {'exact': exact}
    for v in ('exact', *VIEWS):
        if v != 'exact':
            for block in ('AC', 'BC'):
                item, _ = process(binary, v, block, labels, pids, path, buckets[v])
                views[v][block] = item
            edge_lists[v] = buckets.pop(v).finish()
        unions = graph.join(edge_lists[v])
        state = readout(graph, cohorts)
        merges = previous['all_query_groups'] - state['all_query_groups']
        require(0 <= merges <= unions, 'Query merges')
        decision(previous['stages'], state['stages'], len(groups['clean_triple']))
        flags = decision(initial['stages'], state['stages'], len(groups['clean_triple']))
        state.update(unions=unions, query_merges=merges, **flags)
        states[v] = previous = state
        print('Coverage', v, merges, 'CPU', round(combined(), 2), flush=True)
    files = {v: write_private(out / (v + '.bin'), keys) for v, keys in edge_lists.items()}
    files['roots'] = write_private(out / 'roots.bin', graph.roots())
    table = load_roots(out / 'roots.bin', files['roots'], len(rows) + len(pids))
    graph.verify(rows, pids, table)
    background = attachment(table, len(rows), labels, edge_lists.values())
    with path.open('rb') as f:
        stream(f)
    for name, (_, oid) in FILES.items():
        require(sha((ROOT / 'cache/t2' / oid).read_bytes()) == origins[name], 'Source changed')
    require(z == reference(hashes), 'Reference changed')
    return dict(parent=REFERENCE, input_sha256=origins, order=dict(queries=order_sha(rows),
                documents=order_sha(pids)), queries=len(rows), corpus=stats, counts=Counter(labels),
                pilot=pilot, views=views, states=states, background=background, files=files)


def main(run, expected, native):
    require(re.fullmatch('i3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 17 and sha(encode(hashes)) == expected, 'Code pin')
    binary = ROOT / 'tmp/z3003/passages'
    require(binary.resolve() == binary and sha(binary.read_bytes()) == native == BINARY, 'Binary pin')
    resource.setrlimit(resource.RLIMIT_AS, (3 * GIB, 8 * GIB))
    budget()
    os.umask(0o077)
    with (ROOT / 'supply.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = ROOT / 'results' / run
        out.mkdir()
        try:
            start = time.time()
            clock = time.monotonic()
            try:
                with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                    clearml_tcp = True
            except OSError:
                clearml_tcp = False
            base = dict(run=run, start=start, stage='L3.0i', native=native, package=expected,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit(binary, hashes, out)
            require(sha(binary.read_bytes()) == native, 'Binary changed')
            require(combined() <= 3300 and time.monotonic() - clock < 4200, 'Budget')
            require(hashes == {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}, 'Code changed')
            usage = resource.getrusage(resource.RUSAGE_SELF)
            data.update(base, elapsed=time.monotonic() - clock, maxrss_kib=usage.ru_maxrss,
                        cpu_seconds=combined(), child_seconds=cpu(resource.RUSAGE_CHILDREN))
            receipt = save(out / 'receipt.json', data)
            save(out / 'done.json', dict(sha256=receipt))
            print('Done', run, receipt, flush=True)
        except Exception as exc:
            error = dict(failed=time.time(), error=type(exc).__name__,
                         message=str(exc) if type(exc) is ValueError and len(str(exc)) < 32 else '')
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
