#!/usr/bin/env python3

from __future__ import annotations

import tempfile
from pathlib import Path

import bm25v_hybrid_graph_segment as graph_segment


def assert_equal(left: object, right: object, message: str) -> None:
    if left != right:
        raise AssertionError(f'{message}: {left!r} != {right!r}')


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_round_trip() -> None:
    doc_ids = [10, 20, 30, 40]
    graph = {
        10: [20, 30],
        20: [10, 40],
        30: [40],
        40: [10],
    }
    edge_classes = {
        (10, 20): graph_segment.EdgeClass.DENSE,
        (10, 30): graph_segment.EdgeClass.LEXICAL,
        (20, 40): graph_segment.EdgeClass.TITLE,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / 'graph.bm25v'
        size = graph_segment.write_hybrid_graph_segment(
            path,
            doc_ids,
            graph,
            edge_classes=edge_classes,
            lexical_hints={10: 2.5},
            vector_hints={20: 0.75},
        )
        assert_true(size > graph_segment.GRAPH_HEADER_BYTES, 'segment too small')
        segment = graph_segment.HybridGraphSegment.open(path)
        assert_equal(segment.doc_ids, doc_ids, 'doc ids changed')
        assert_equal(segment.node_count, 4, 'node count changed')
        assert_equal(segment.edge_count, 6, 'edge count changed')
        assert_equal(segment.neighbor_doc_ids(10), [20, 30], 'neighbors differ')
        assert_equal(segment.neighbor_doc_ids(30), [40], 'neighbors differ')
        assert_true(segment.node(0).lexical_hint > 2.4, 'lexical hint missing')
        assert_true(segment.node(1).vector_hint > 0.7, 'vector hint missing')


def test_deterministic_traversal() -> None:
    doc_ids = [1, 2, 3, 4, 5]
    graph = {
        1: [2, 3],
        2: [4],
        3: [5],
        4: [],
        5: [],
    }
    scores = {
        1: 0.1,
        2: 0.5,
        3: 0.4,
        4: 0.9,
        5: 0.8,
    }
    blob = graph_segment.pack_hybrid_graph_segment(doc_ids, graph)
    segment = graph_segment.HybridGraphSegment(blob)
    result = segment.traverse([1], scores, visit_budget=5, top_k=3)
    assert_equal(result.visited_doc_ids, [1, 2, 3, 4, 5], 'visited changed')
    assert_equal(result.ranked_doc_ids, [4, 5, 2], 'ranking changed')


def test_source_aware_traversal() -> None:
    doc_ids = [1, 2, 3, 4, 5]
    graph = {
        1: [2, 3],
        2: [4],
        3: [5],
        4: [],
        5: [],
    }
    edge_classes = {
        (1, 2): graph_segment.EdgeClass.TITLE,
        (1, 3): graph_segment.EdgeClass.DENSE,
        (2, 4): graph_segment.EdgeClass.LEXICAL,
        (3, 5): graph_segment.EdgeClass.DENSE,
    }
    score_hints = {
        (1, 2): 4.0,
        (2, 4): 2.0,
    }
    blob = graph_segment.pack_hybrid_graph_segment(
        doc_ids,
        graph,
        edge_classes=edge_classes,
        lexical_hints={2: 3.0, 4: 2.0},
        score_hints=score_hints,
    )
    segment = graph_segment.HybridGraphSegment(blob)
    result = segment.traverse_source_aware(
        {1: 10.0},
        visit_budget=5,
        top_k=3,
    )
    assert_equal(result.visited_doc_ids, [1, 2, 3, 4, 5], 'visited changed')
    assert_equal(result.ranked_doc_ids[:2], [1, 2], 'source order changed')


def test_invalid_magic() -> None:
    blob = bytearray(graph_segment.pack_hybrid_graph_segment([1], {1: []}))
    blob[0:4] = b'NOPE'
    try:
        graph_segment.HybridGraphSegment(bytes(blob))
    except ValueError as exc:
        assert_true('magic' in str(exc), 'wrong error for invalid magic')
        return
    raise AssertionError('invalid magic was accepted')


def main() -> None:
    test_round_trip()
    test_deterministic_traversal()
    test_source_aware_traversal()
    test_invalid_magic()
    print('BM25v hybrid graph segment tests passed')


if __name__ == '__main__':
    main()
