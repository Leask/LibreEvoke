#ifndef II42_FILTER_H
#define II42_FILTER_H

#include "postgres.h"

#include "utils/jsonb.h"
#include "utils/relcache.h"

/* Resolve a structured predicate under the caller's active MVCC snapshot. */
void ii42_filter_collect_tid_keys(
    Relation heap_relation,
    Jsonb *filters,
    uint64 **keys_out,
    size_t *key_count_out
);

#endif
