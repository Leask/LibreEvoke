#ifndef II42_SEGMENT_PAGES_H
#define II42_SEGMENT_PAGES_H

#include "postgres.h"

#include "utils/rel.h"

#include "ii42_segments.h"

/*
 * Append one immutable object as a contiguous page chain. The object is not
 * reachable until its returned reference is published by the metapage.
 */
void ii42_segment_pages_write(
    Relation index_relation,
    ii42_segment_object_kind object_kind,
    uint64 object_id,
    uint64 owner_manifest_id,
    const uint8 *object_bytes,
    Size object_size,
    ii42_segment_object_ref *ref_out
);

/*
 * Read and validate an immutable page chain. The caller owns the returned
 * palloc allocation.
 */
uint8 *ii42_segment_pages_read(
    Relation index_relation,
    const ii42_segment_object_ref *ref,
    Size *object_size_out
);

#endif
