"""L1.1c: bounded, resumable capture of official UK written answers, no model calls."""

import hashlib
import html
import json
from pathlib import Path
import re
import time

import requests

from l1_encode import check, write_json

URL = 'https://questions-statements-api.parliament.uk/api/writtenquestions/questions'
DATE = '2026-12-09'
END = '2026-12-21'
STOP = re.compile(r'I (?:will write|refer the hon|am not able to provide)|'
                  r'(?:attached|holding answer|disproportionate cost|'
                  r'will be answered|will respond|pursuant to)', re.I)


def clean(text):
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', text or '')).split())


def eligible(row):
    if not (DATE <= (row['dateTabled'] or '')[:10] <= row['dateAnswered'][:10] <= END):
        return False
    return not any(row.get(k) for k in (
        'groupedQuestions', 'isWithdrawn', 'answerIsHolding',
        'answerIsCorrection', 'attachmentCount',
    ))


def pair(row):
    q = clean(row['questionText'])
    a = clean(row['answerText'])
    if (not eligible(row) or STOP.search(a) or not 12 <= len(q.split()) <= 85
            or not 32 <= len(a.split()) <= 210 or q in a):
        return None
    return dict(id=row['id'], query=q, answer=a, tabled=row['dateTabled'],
                answered=row['dateAnswered'])


def get(session, url, **params):
    for attempt in range(4):
        time.sleep(.45 * (2**attempt))
        try:
            r = session.get(url, params=params, timeout=18)
            if r.status_code == 429:
                time.sleep(max(30, int(r.headers.get('Retry-After', 30))))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 3:
                raise
    raise RuntimeError('API rate limit')


def capture(folder, size=512):
    folder.mkdir(exist_ok=True, parents=True)
    session = requests.Session()
    session.headers['User-Agent'] = 'LibreEvoke-Research/1.1 text retrieval evaluation'
    ids = folder / 'ids.json'
    if not ids.exists():
        rows = {}
        skip = 0
        for _ in range(60):
            result = get(session, URL, answeredWhenFrom=DATE, answeredWhenTo=END,
                         tabledWhenFrom=DATE, includeQuestionGrouping='true',
                         skip=skip, take=100)
            if not result['results']:
                break
            for hit in result['results']:
                r = hit['value']
                if eligible(r):
                    rows[r['id']] = r
            skip += len(result['results'])
            if skip >= result['totalResults'] or len(rows) >= 1400:
                break
        order = sorted(rows, key=lambda i: hashlib.sha256(f'l11:{i}'.encode()).digest())
        print('eligible IDs', len(order))
        write_json(ids, order)
    observed, seen_q, seen_a = [], set(), set()
    for idx, number in enumerate(json.loads(ids.read_text())[:1100]):
        item = folder / f'{int(number)}.json'
        if not item.exists():
            row = get(session, f'{URL}/{number}')['value']
            check(row['id'] == number, 'detail mismatch')
            write_json(item, pair(row))
        p = json.loads(item.read_text())
        if p and p['query'].casefold() not in seen_q and p['answer'].casefold() not in seen_a:
            seen_q.add(p['query'].casefold())
            seen_a.add(p['answer'].casefold())
            observed.append(p)
        if idx % 50 == 0:
            print(idx, len(observed), flush=True)
        if len(observed) == size:
            break
    check(len(observed) >= 256, 'Insufficient fresh pairs')
    write_json(folder / 'pairs.json', observed)
    print('captured', len(observed))


if __name__ == '__main__':
    capture(Path('data/parliament'))
