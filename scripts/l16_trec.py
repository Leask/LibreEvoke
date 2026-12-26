"""Extract only the judged TREC DL 19/20 passage pool. No benchmark scoring."""

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request

import pyarrow.parquet as pq

from l1_encode import bind, check, digest

ROOT = 'https://huggingface.co/datasets/'
RCP = 'fabianschmidt-cohere/rcp-ndcg-trecdl/resolve/ee65bffbd2dda46c1204e767118d428f32c3cfaf/'
REL = {
    19: ('7ddd28ded78c10f621bed76e0b69cfee5eb85b51', '490f1f8740a2b2db'),
    20: ('2e1a1ff81bed6a4bac2a243b836845ba230115d5', '251954f1f758bd23'),
}
DATA = Path('data')


def table(path, hashes, columns=None):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(ROOT + path, timeout=75) as res:
                raw = res.read(145_000_001)
            check(0 < len(raw) <= 145_000_000, 'Unexpected shard')
            hashes[path] = hashlib.sha256(raw).hexdigest()
            return pq.read_table(io.BytesIO(raw), columns=columns, use_threads=False)
        except (TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(3)


def collect():
    hashes, topics, labels, wanted = {}, [], [], set()
    for yr, (rev, key) in REL.items():
        folder = RCP + f'trec_dl_20{yr}/'
        qs = table(folder + 'queries.parquet', hashes).to_pylist()
        queries = {str(r['id']): r['text'] for r in qs}
        cols = ['query-id', 'corpus-id', 'score']
        qrels = table(folder + 'qrels.parquet', hashes, cols).to_pylist()
        pool = {(str(r['query-id']), str(r['corpus-id'])): int(r['score']) for r in qrels}
        path = f'dmrau/trec_dl{yr}-qrels/resolve/{rev}/data/test-00000-of-00001-{key}.parquet'
        human = table(path, hashes, cols).to_pylist()
        docs = defaultdict(dict)
        for row in human:
            q = str(row['query-id'])
            d = str(row['corpus-id'])
            y = int(row['score'])
            check(d not in docs[q] and y in range(4) and pool[q, d] == y, 'Qrel mismatch')
            docs[q][d] = y
        check((len(docs), len(human)) == {19: (43, 9260), 20: (54, 11386)}[yr], 'Coverage')
        for qid, row in sorted(docs.items()):
            ids = sorted(row, key=int)
            check(len(ids) >= 20, 'Judged pool too short')
            topics.append(dict(year=yr, key=qid, query=queries[qid], ids=ids))
            labels.append([row[k] for k in ids])
            wanted.update(ids)
        print('checked qrels', yr, len(human))
    bind(DATA / 'topics.json', topics)
    bind(DATA / 'held-grades.json', labels)
    corpus = {}
    for i in range(9):
        name = RCP + f'corpus/shard_{i:05d}.parquet'
        cache = DATA / f'passages-{i}.json'
        if not cache.exists():
            t = table(name, hashes, ['id', 'text'])
            found = {}
            for b in t.to_batches(max_chunksize=8192):
                for j, key in enumerate(b.column(0).to_pylist()):
                    if str(key) in wanted:
                        found[str(key)] = b.column(1)[j].as_py()
            bind(cache, dict(source=hashes[name], docs=found))
        shard = json.loads(cache.read_text())
        hashes[name] = shard['source']
        check(not set(corpus).intersection(shard['docs']), 'Repeated id')
        corpus.update(shard['docs'])
        print('shard', i, len(corpus), len(wanted))
    check(set(corpus) == wanted and all(corpus.values()), 'Incomplete corpus')
    files = {p.name: digest(p) for p in DATA.glob('*.json')}
    bind(Path('results/trec.json'), dict(sources=hashes, files=files, documents=len(wanted),
                                         code=digest(Path(__file__))))


if __name__ == '__main__':
    collect()
