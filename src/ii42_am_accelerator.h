#ifndef II42_AM_ACCELERATOR_H
#define II42_AM_ACCELERATOR_H

#include "postgres.h"

#include "common/relpath.h"
#include "utils/rel.h"

#include "ii42_core.h"
#include "ii42_segment_pages.h"

#define II42_AM_ACCELERATOR_SORT_MEMORY_MAX_KB \
    (UINT64_C(1024) * 1024)

extern double ii42_test_semantic_accelerator_posting_mass;
extern double ii42_test_semantic_accelerator_candidate_alpha_mass;
extern double ii42_test_semantic_accelerator_retained_term_mass;

/*
 * Derive an accelerator from one fully converged exact root. This never runs
 * the encoder; the caller publishes the returned descendant with the normal
 * root compare-and-swap path.
 */
bool ii42_am_prepare_converged_accelerator(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_query_context *context,
    ii42_segment_page_reuse_arena *reuse_arena,
    uint64 scope_output_budget,
    volatile bool *reader_fence_locked_out,
    bool *memory_blocked_out,
    uint64 *scope_required_bytes_out,
    ii42_segment_manifest *next_manifest,
    ii42_segment_cow_result *result_out
);

#endif
