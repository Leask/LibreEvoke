#!/usr/bin/env python3

from __future__ import annotations

import tempfile
from pathlib import Path

from research_sae_milestone4_evidence_payload import (
    COMPACT_MAGIC,
    EvidencePayload,
    build_payload,
)


def run_smoke(base: Path) -> None:
    rows = [
        {'t:cuda': 2.0, 's:1': 1.0},
        {'t:cuda': 1.0, 't:kernel': 1.5},
        {'s:1': 3.0, 't:graph': 1.0},
    ]
    payload = build_payload(rows=rows, doc_ids=['d1', 'd2', 'd3'], head_size=2)
    path = base / 'evidence_payload.bin'
    payload.write(path)
    decoded = EvidencePayload.read(path)
    ranking, counters = decoded.query(
        {'t:cuda': 1.0, 's:1': 1.0},
        top_k=3,
    )
    doc_ids = [doc_id for doc_id, _score in ranking]
    if doc_ids != ['d1', 'd3', 'd2']:
        raise AssertionError(f'unexpected ranking: {ranking}')
    if counters['postings_touched'] != 4.0:
        raise AssertionError(f'unexpected head postings: {counters}')
    if counters['candidate_docs'] != 3.0:
        raise AssertionError(f'unexpected candidates: {counters}')
    if decoded.atoms != payload.atoms:
        raise AssertionError('atom dictionary did not round-trip')
    compact = build_payload(
        rows=rows,
        candidate_rows=rows,
        doc_ids=['d1', 'd2', 'd3'],
        head_size=2,
        doc_row_budget=1,
        magic=COMPACT_MAGIC,
    )
    compact_path = base / 'evidence_payload_compact.bin'
    compact.write(compact_path)
    compact_decoded = EvidencePayload.read(compact_path)
    compact_ranking, compact_counters = compact_decoded.query(
        {'t:cuda': 1.0, 's:1': 1.0},
        top_k=3,
    )
    compact_doc_ids = [doc_id for doc_id, _score in compact_ranking]
    if compact_doc_ids != ['d3', 'd1']:
        raise AssertionError(f'unexpected compact ranking: {compact_ranking}')
    if compact_counters['postings_touched'] != 4.0:
        raise AssertionError(f'unexpected compact postings: {compact_counters}')
    if compact_counters['candidate_docs'] != 3.0:
        raise AssertionError(f'unexpected compact candidates: {compact_counters}')
    if compact_decoded.magic != COMPACT_MAGIC:
        raise AssertionError('compact payload magic did not round-trip')
    print('evidence payload smoke passed')


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='sae_evidence_payload_') as tmp:
        run_smoke(Path(tmp))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
