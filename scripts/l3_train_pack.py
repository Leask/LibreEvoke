"""Construct private, immutable TRAIN inputs. No model scoring or gradients."""

from collections import Counter
from itertools import islice
import json
from pathlib import Path

from l3_anchor_frame import STAGES, complete_groups, frame, tokenize
from l3_contexts import PACKAGE, PARENT
from l3_disclosure import Question, _families, compile_arm
from l3_isolation import load_roots, order_sha, unpack
from l3_isolation_verify import corpus_ids, read_array
from l3_lex_cache_run import WITNESS, verified
from l3_lex_score import Lexical
from l3_lex_verify import load
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_graph_run import guard
from l3_t2_text import COLLECTION, source
from l3_train_draw import draw, signs, split
from l3_train_reader import pinned, read, serialize
from l3_visibility import payload, raw_inputs, witness
from l3_visibility_pilot import checked, package, receipt, student_pins, tokenizer
from l3_visibility_run import ancestors, query_rows, records


ANCHOR = '5596d8364a3443d65a668c4f6a6c8e6a6e8bbcb43dc50d666b6648542b4a1620'
TF = '6c09213a350b95e144d2e92ff5e8c87e99709d90d47cc8db3374b2b00896539e'
MASKS = dict(blind=(0, 0), first=(1, 0), second=(0, 1), both=(1, 1), noise=(1, 1))
STEPS = (32, 256, 2048)


def lexical(order):
    from l3_lex_coverage import Probe, regex

    evidence = verified('y3001', WITNESS)
    work = verified('w3001', evidence['parent'])
    spec = verified('v3001', work['parent'])
    lib = ROOT / 'tmp/v3001/probe.so'
    require(sha(checked(lib)) == spec['build']['library']
            and regex.__version__ == spec['regex'], 'ICU probe')
    for name, digest in spec['build']['icu'].items():
        path = Path('/usr/lib/x86_64-linux-gnu') / name
        require(sha(path.read_bytes()) == digest, 'ICU library')
    arrays = load(ROOT / 'results/tf3001', TF, source=COLLECTION, order=order)
    return Lexical(*arrays), Probe(lib)


def inputs(tok, probe, topics, fit, raw):
    out = {}
    it = iter(fit)
    while batch := list(islice(it, 16)):
        texts = [raw[i] for i in batch]
        words = raw_inputs(tok, texts)
        witness(tok, texts, 'query', words)
        for i, text, ids in zip(batch, texts, words, strict=True):
            require(ids and topics[i] not in out, 'Question')
            out[topics[i]] = Question(payload(ids, 'query'), tuple(sorted(probe(text))))
    return out


def materialize(out, selection, plans, exposed, blind, tokens, questions, index):
    def store(name, data):
        digest = save(out / name, data)
        raw = pinned(out / name, digest)
        require(raw == encode(data) + b'\n', 'Readback')
        files[name] = digest
        return raw

    files = {}
    private = dict(split=selection._asdict(),
                   endpoints=[(p.shown, p.diagnostic) for p in plans])
    require(json.loads(store('roles.json', private)) == json.loads(encode(private)), 'Roles')
    by_query = {v.query: (v, offset) for v, offset in exposed}
    require(len(by_query) == len(exposed) == len(blind) == len(plans) == len(selection.fit),
            'Query match')
    for v, offset in blind:
        ref, values = by_query[v.query]
        require(v[:2] == ref[:2] and v.directions == (0, 0) and offset == values,
                'Disclosure changed inputs')

    rows = []
    labels = {k: [] for k in MASKS}
    prefixes = {}
    for i, plan in zip(selection.fit, plans, strict=True):
        q = questions[plan.topic]
        view, offsets = by_query[q.student]
        target = {tokens[p]: p for p in plan.shown}
        require(set(view.documents) == set(target)
                and all(tokens[p] not in target for p in plan.diagnostic), 'Display identity')
        display = [target[x] for x in view.documents]
        winners = {plan.shown[0], plan.shown[2]}
        require(display[4] == plan.shown[4] and all(
            (display[j] in winners) != (display[j + 1] in winners)
            and view.directions[j // 2] == (1 if display[j] in winners else -1)
            for j in (0, 2)), 'Direction binding')
        if len(rows) < STEPS[0]:
            full = index.score(q.lexical, 1.).scores
            require(tuple(full[target[x]] for x in view.documents) == offsets, 'Full BM25')
        rows.append(serialize(view, offsets))
        for k, sign in signs(view.directions, i).items():
            labels[k].append(sign)
        if len(rows) in STEPS:
            prefixes[str(len(rows))] = dict(
                inputs=sha(encode(rows)),
                labels={k: sha(encode(v)) for k, v in labels.items()})
    data = store('inputs.json', rows)
    for k, mask in MASKS.items():
        raw = store(k + '.json', labels[k])
        check = read(data, raw, mask, len(rows))
        for j, ((v, values), plan) in enumerate(zip(check, plans, strict=True)):
            ref, offset = by_query[questions[plan.topic].student]
            require(v[:2] == ref[:2] and values == offset
                    and v.directions == labels[k][j], 'Arm readback')
    return files, prefixes


def prepare(out):
    guard()
    root = ROOT / 'results'
    anchor = receipt(root / 'anchor3002', ANCHOR)['result']
    current = receipt(root / 'f3001', PARENT)
    code = package(ROOT / 'code/f3001')
    require(current['code'] == code and sha(encode(code)) == current['package'] == PACKAGE,
            'Parent package')
    pilot, graph = ancestors(code)
    table, ref = source()
    path = ROOT / 'cache/t2' / COLLECTION
    origins = {k: v['sha256'] for k, v in ref['origins'].items()}
    require({**origins, 'collection.tsv': COLLECTION} == graph['input_sha256']
            == current['input_sha256'] == anchor['sources'], 'Input drift')
    n, m = 258042, 2303643
    order = current['order']
    require(order == graph['order'] and order_sha(table) == order['queries']
            and len(table) == n and sum(map(len, table.values())) == 1613421, 'Query order')
    positions = {key: i for i, key in enumerate(corpus_ids(path, graph))}
    require(len(positions) == m, 'Document universe')
    roots = load_roots(root / 'f3001/roots.bin', current['roots'], n + m)
    edges = {unpack(k) for key in ('exact', 'full', 'prefix')
             for k in read_array(root / 'i3002', graph, key)}
    require(len(edges) == 45063 and len(set(roots[:n])) == 206299, 'Frame edges')
    total, rows, owners, subset = complete_groups(table, positions, roots, edges)
    require(total == anchor['groups'] == 9400 and len(rows) == 5171
            and len(owners) == 48377, 'Frame counts')
    tok, versions = tokenizer()
    require(versions == current['versions'] == pilot['versions'] == anchor['versions'], 'Stack')
    data = records(path, 0, m, COLLECTION, order['documents'], wanted=owners)
    tokens = tokenize(tok, data)
    require(frame(rows, owners, subset, tokens, STAGES) == anchor['frame'], 'Anchor mismatch')
    print('Frame verified', flush=True)

    groups = _families(roots, n, set(rows), edges, tokens)
    topics = list(table)
    plans = {}
    for i, topic in enumerate(topics):
        if roots[i] in rows:
            plan = draw(i, topic, rows[roots[i]], groups)
            if plan is not None:
                plans[i] = plan
    require(len(plans) == anchor['frame']['after']['eligible'] == 3297, 'Eligible topics')
    selection = split(plans, roots[:n])
    chosen = tuple(plans[i] for i in selection.fit)
    keep = {roots[i] for i in selection.fit}
    selected = {p: v for p, v in tokens.items() if owners[p] in keep}
    general = Counter(roots[i] for i in selection.general)
    population = Counter(roots[:n])
    require(keep.isdisjoint(selection.reserved)
            and len(selection.reserved) == len(general) + 1249, 'Reserve')
    print('Roles locked', sha(encode(selection)), flush=True)
    guard()
    index, probe = lexical(order['documents'])
    questions = inputs(tok, probe, topics, selection.fit, query_rows(table, graph))
    private = dict(table=table, positions=positions, roots=roots, edges=edges,
                   tokens=selected, questions=questions, index=index, scale=1.)
    exposed = compile_arm(chosen, (True, True), **private)
    blind = compile_arm(chosen, (False, False), **private)
    files, prefixes = materialize(out, selection, chosen, exposed, blind, selected, questions, index)
    student_pins()
    guard()
    return dict(parents=dict(anchor=ANCHOR, census=PARENT, tf=TF), versions=versions,
                sources=anchor['sources'], order=order, roles=sha(encode(selection)),
                fit=len(chosen), depth=len(selection.depth), general=len(selection.general),
                general_roots=len(general), largest=max(general.values()),
                general_effective=len(selection.general) ** 2 / sum(v * v for v in general.values()),
                reserved_roots=len(selection.reserved),
                reserved_topics=sum(population[k] for k in selection.reserved),
                full_bm25_rows=STEPS[0], prefixes=prefixes, files=files)
