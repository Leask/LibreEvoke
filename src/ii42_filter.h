#ifndef II42_FILTER_H
#define II42_FILTER_H

#include "postgres.h"

#include "utils/jsonb.h"
#include "utils/relcache.h"

#include "ii42_segments.h"

/*
 * Resolve eq/in/overlap from same-root INCLUDE scope postings. Unsupported
 * predicates return false so the caller can use the exact SQL fallback.
 */
bool ii42_filter_try_scope_bitmap(
    Relation index_relation,
    Relation heap_relation,
    const ii42_segment_read_root *root,
    Jsonb *filters,
    uint8 **bitmap_out,
    uint64 *document_slot_count_out,
    uint64 *allowed_document_count_out
);

/* Resolve a structured predicate under the caller's active MVCC snapshot. */
void ii42_filter_collect_tid_keys(
    Relation heap_relation,
    Jsonb *filters,
    uint64 **keys_out,
    size_t *key_count_out
);

#endif
