#!/usr/bin/env python3
"""Compact BM25v all-in-one hybrid graph segment prototype."""

from __future__ import annotations

import heapq
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path


GRAPH_MAGIC = b'BM25VG1\0'
GRAPH_VERSION = 1
GRAPH_HEADER_FORMAT = '<8sIIIIQQQQQQ24s'
GRAPH_NODE_FORMAT = '<QIIff'
GRAPH_EDGE_FORMAT = '<IB3xf'
GRAPH_HEADER_BYTES = struct.calcsize(GRAPH_HEADER_FORMAT)
GRAPH_NODE_BYTES = struct.calcsize(GRAPH_NODE_FORMAT)
GRAPH_EDGE_BYTES = struct.calcsize(GRAPH_EDGE_FORMAT)
GRAPH_RESERVED_BYTES = b'\0' * 24


class EdgeClass(IntEnum):
    HYBRID = 0
    DENSE = 1
    LEXICAL = 2
    TITLE = 3
    MUTABLE_TAIL = 4


@dataclass(frozen=True)
class GraphNode:
    doc_id: int
    first_edge: int
    edge_count: int
    lexical_hint: float
    vector_hint: float


@dataclass(frozen=True)
class GraphEdge:
    target_slot: int
    edge_class: int
    score_hint: float


@dataclass(frozen=True)
class GraphTraversalResult:
    ranked_doc_ids: list[int]
    visited_doc_ids: list[int]
    candidate_count: int


def pack_hybrid_graph_segment(
    doc_ids: list[int],
    graph: dict[int, list[int]],
    *,
    edge_classes: dict[tuple[int, int], int] | None = None,
    lexical_hints: dict[int, float] | None = None,
    vector_hints: dict[int, float] | None = None,
    score_hints: dict[tuple[int, int], float] | None = None,
) -> bytes:
    """Pack a deterministic hybrid graph segment."""
    edge_classes = edge_classes or {}
    lexical_hints = lexical_hints or {}
    vector_hints = vector_hints or {}
    score_hints = score_hints or {}
    doc_slot_by_id = {doc_id: index for index, doc_id in enumerate(doc_ids)}

    node_records: list[GraphNode] = []
    edge_records: list[GraphEdge] = []
    for doc_id in doc_ids:
        first_edge = len(edge_records)
        target_slots = sorted({
            doc_slot_by_id[target]
            for target in graph.get(doc_id, ())
            if target in doc_slot_by_id and target != doc_id
        })
        for target_slot in target_slots:
            target_doc_id = doc_ids[target_slot]
            edge_key = (doc_id, target_doc_id)
            edge_records.append(
                GraphEdge(
                    target_slot=target_slot,
                    edge_class=int(
                        edge_classes.get(edge_key, EdgeClass.HYBRID),
                    ),
                    score_hint=float(score_hints.get(edge_key, 0.0)),
                )
            )
        node_records.append(
            GraphNode(
                doc_id=doc_id,
                first_edge=first_edge,
                edge_count=len(edge_records) - first_edge,
                lexical_hint=float(lexical_hints.get(doc_id, 0.0)),
                vector_hint=float(vector_hints.get(doc_id, 0.0)),
            )
        )

    nodes_offset = GRAPH_HEADER_BYTES
    edges_offset = nodes_offset + len(node_records) * GRAPH_NODE_BYTES
    total_bytes = edges_offset + len(edge_records) * GRAPH_EDGE_BYTES
    header = struct.pack(
        GRAPH_HEADER_FORMAT,
        GRAPH_MAGIC,
        GRAPH_VERSION,
        GRAPH_HEADER_BYTES,
        GRAPH_NODE_BYTES,
        GRAPH_EDGE_BYTES,
        len(node_records),
        len(edge_records),
        nodes_offset,
        edges_offset,
        total_bytes,
        0,
        GRAPH_RESERVED_BYTES,
    )
    chunks = [header]
    chunks.extend(
        struct.pack(
            GRAPH_NODE_FORMAT,
            node.doc_id,
            node.first_edge,
            node.edge_count,
            node.lexical_hint,
            node.vector_hint,
        )
        for node in node_records
    )
    chunks.extend(
        struct.pack(
            GRAPH_EDGE_FORMAT,
            edge.target_slot,
            edge.edge_class,
            edge.score_hint,
        )
        for edge in edge_records
    )
    return b''.join(chunks)


def write_hybrid_graph_segment(
    path: Path,
    doc_ids: list[int],
    graph: dict[int, list[int]],
    *,
    edge_classes: dict[tuple[int, int], int] | None = None,
    lexical_hints: dict[int, float] | None = None,
    vector_hints: dict[int, float] | None = None,
    score_hints: dict[tuple[int, int], float] | None = None,
) -> int:
    blob = pack_hybrid_graph_segment(
        doc_ids,
        graph,
        edge_classes=edge_classes,
        lexical_hints=lexical_hints,
        vector_hints=vector_hints,
        score_hints=score_hints,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return len(blob)


class HybridGraphSegment:
    """Read-only compact hybrid graph segment."""

    def __init__(self, blob: bytes):
        self._blob = blob
        (
            magic,
            version,
            header_bytes,
            node_bytes,
            edge_bytes,
            node_count,
            edge_count,
            nodes_offset,
            edges_offset,
            total_bytes,
            _flags,
            _reserved,
        ) = struct.unpack_from(GRAPH_HEADER_FORMAT, blob, 0)
        if magic != GRAPH_MAGIC:
            raise ValueError('invalid BM25v hybrid graph segment magic')
        if version != GRAPH_VERSION:
            raise ValueError(f'unsupported BM25v graph version: {version}')
        if header_bytes != GRAPH_HEADER_BYTES:
            raise ValueError('unexpected BM25v graph header size')
        if node_bytes != GRAPH_NODE_BYTES:
            raise ValueError('unexpected BM25v graph node size')
        if edge_bytes != GRAPH_EDGE_BYTES:
            raise ValueError('unexpected BM25v graph edge size')
        if total_bytes != len(blob):
            raise ValueError('BM25v graph segment size mismatch')
        self.node_count = int(node_count)
        self.edge_count = int(edge_count)
        self.nodes_offset = int(nodes_offset)
        self.edges_offset = int(edges_offset)
        self.total_bytes = int(total_bytes)
        self._doc_ids: list[int] = []
        self._slot_by_doc_id: dict[int, int] = {}
        self._nodes: list[GraphNode] = []
        for slot in range(self.node_count):
            node = self._read_node(slot)
            self._nodes.append(node)
            self._doc_ids.append(node.doc_id)
            self._slot_by_doc_id[node.doc_id] = slot
        self._neighbors_by_slot: list[list[int]] = []
        self._edges_by_slot: list[list[GraphEdge]] = []
        for node in self._nodes:
            neighbors: list[int] = []
            edges: list[GraphEdge] = []
            for offset in range(node.edge_count):
                edge = self.edge(node.first_edge + offset)
                neighbors.append(self._doc_ids[edge.target_slot])
                edges.append(edge)
            self._neighbors_by_slot.append(neighbors)
            self._edges_by_slot.append(edges)

    @classmethod
    def open(cls, path: Path) -> HybridGraphSegment:
        return cls(path.read_bytes())

    @property
    def doc_ids(self) -> list[int]:
        return list(self._doc_ids)

    def slot_for_doc_id(self, doc_id: int) -> int | None:
        return self._slot_by_doc_id.get(doc_id)

    def _read_node(self, slot: int) -> GraphNode:
        if slot < 0 or slot >= self.node_count:
            raise IndexError('BM25v graph node slot out of range')
        offset = self.nodes_offset + slot * GRAPH_NODE_BYTES
        doc_id, first_edge, edge_count, lexical_hint, vector_hint = (
            struct.unpack_from(GRAPH_NODE_FORMAT, self._blob, offset)
        )
        return GraphNode(
            doc_id=int(doc_id),
            first_edge=int(first_edge),
            edge_count=int(edge_count),
            lexical_hint=float(lexical_hint),
            vector_hint=float(vector_hint),
        )

    def node(self, slot: int) -> GraphNode:
        if slot < 0 or slot >= self.node_count:
            raise IndexError('BM25v graph node slot out of range')
        return self._nodes[slot]

    def edge(self, edge_index: int) -> GraphEdge:
        if edge_index < 0 or edge_index >= self.edge_count:
            raise IndexError('BM25v graph edge index out of range')
        offset = self.edges_offset + edge_index * GRAPH_EDGE_BYTES
        target_slot, edge_class, score_hint = struct.unpack_from(
            GRAPH_EDGE_FORMAT,
            self._blob,
            offset,
        )
        return GraphEdge(
            target_slot=int(target_slot),
            edge_class=int(edge_class),
            score_hint=float(score_hint),
        )

    def neighbor_doc_ids(self, doc_id: int) -> list[int]:
        slot = self.slot_for_doc_id(doc_id)
        if slot is None:
            return []
        return self._neighbors_by_slot[slot]

    def _source_aware_edge_priority(
        self,
        current_priority: float,
        edge: GraphEdge,
    ) -> float:
        target_node = self._nodes[edge.target_slot]
        if edge.edge_class == int(EdgeClass.TITLE):
            class_bonus = 1.20
        elif edge.edge_class == int(EdgeClass.LEXICAL):
            class_bonus = 1.00
        elif edge.edge_class == int(EdgeClass.DENSE):
            class_bonus = 0.85
        elif edge.edge_class == int(EdgeClass.MUTABLE_TAIL):
            class_bonus = 1.10
        else:
            class_bonus = 0.95
        source_hint = min(max(edge.score_hint, 0.0), 16.0) * 0.05
        lexical_hint = min(max(target_node.lexical_hint, 0.0), 16.0) * 0.01
        return current_priority * 0.82 + class_bonus + source_hint + lexical_hint

    def traverse(
        self,
        entry_doc_ids: list[int],
        score_by_doc_id: dict[int, float],
        *,
        visit_budget: int,
        top_k: int,
    ) -> GraphTraversalResult:
        visited: set[int] = set()
        queued: set[int] = set()
        heap: list[tuple[float, int]] = []
        for doc_id in entry_doc_ids:
            if doc_id in queued:
                continue
            if doc_id not in score_by_doc_id:
                continue
            if self.slot_for_doc_id(doc_id) is None:
                continue
            heapq.heappush(heap, (-score_by_doc_id[doc_id], doc_id))
            queued.add(doc_id)

        while heap and len(visited) < visit_budget:
            _, doc_id = heapq.heappop(heap)
            if doc_id in visited:
                continue
            visited.add(doc_id)
            for neighbor in self.neighbor_doc_ids(doc_id):
                if neighbor in queued or neighbor in visited:
                    continue
                if neighbor not in score_by_doc_id:
                    continue
                heapq.heappush(heap, (-score_by_doc_id[neighbor], neighbor))
                queued.add(neighbor)

        ranked = sorted(
            visited,
            key=lambda doc_id: (-score_by_doc_id.get(doc_id, 0.0), doc_id),
        )[:top_k]
        return GraphTraversalResult(
            ranked_doc_ids=ranked,
            visited_doc_ids=sorted(visited),
            candidate_count=len(visited),
        )

    def traverse_source_aware(
        self,
        entry_priorities: dict[int, float],
        *,
        visit_budget: int,
        top_k: int,
    ) -> GraphTraversalResult:
        visited: set[int] = set()
        expanded: set[int] = set()
        queued: set[int] = set()
        priority_by_doc_id: dict[int, float] = {}
        heap: list[tuple[float, int]] = []
        for doc_id, priority in entry_priorities.items():
            if doc_id in queued:
                continue
            if self.slot_for_doc_id(doc_id) is None:
                continue
            priority_by_doc_id[doc_id] = float(priority)
            heapq.heappush(heap, (-float(priority), doc_id))
            queued.add(doc_id)
            if len(visited) < visit_budget:
                visited.add(doc_id)

        while heap and len(visited) < visit_budget:
            negative_priority, doc_id = heapq.heappop(heap)
            if doc_id in expanded:
                continue
            expanded.add(doc_id)
            slot = self.slot_for_doc_id(doc_id)
            if slot is None:
                continue
            current_priority = -negative_priority
            for edge in self._edges_by_slot[slot]:
                neighbor = self._doc_ids[edge.target_slot]
                priority = self._source_aware_edge_priority(
                    current_priority,
                    edge,
                )
                previous = priority_by_doc_id.get(neighbor)
                if previous is not None and previous >= priority:
                    continue
                priority_by_doc_id[neighbor] = priority
                heapq.heappush(heap, (-priority, neighbor))
                queued.add(neighbor)
                if neighbor not in visited and len(visited) < visit_budget:
                    visited.add(neighbor)

        ranked = sorted(
            visited,
            key=lambda doc_id: (-priority_by_doc_id.get(doc_id, 0.0), doc_id),
        )[:top_k]
        return GraphTraversalResult(
            ranked_doc_ids=ranked,
            visited_doc_ids=sorted(visited),
            candidate_count=len(visited),
        )
