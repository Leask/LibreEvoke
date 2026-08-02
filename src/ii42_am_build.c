#include "postgres.h"

#include <stdlib.h>

#include "ii42_am_build.h"

#define II42_AM_REBUILD_MEMORY_ESTIMATE_MULTIPLIER 6
#define II42_AM_COMPACT_REBUILD_MEMORY_ESTIMATE_MULTIPLIER 4
#define II42_AM_SPILL_REBUILD_MEMORY_ESTIMATE_MULTIPLIER 2
#define II42_AM_STANDARD_REBUILD_BUDGET_HEADROOM_NUM 3
#define II42_AM_STANDARD_REBUILD_BUDGET_HEADROOM_DEN 5
#define II42_AM_COMPACT_REBUILD_BUDGET_HEADROOM_NUM 3
#define II42_AM_COMPACT_REBUILD_BUDGET_HEADROOM_DEN 4
#define II42_AM_STANDARD_REBUILD_MAX_PAYLOAD_BYTES \
    (UINT64_C(1024) * 1024 * 1024)
#define II42_AM_COMPACT_REBUILD_MAX_PAYLOAD_BYTES \
    (UINT64_C(512) * 1024 * 1024)
#define II42_AM_SEMANTIC_BUILD_FIXED_WORKSPACE_BYTES \
    (UINT64_C(32) * 1024 * 1024)

static uint64
ii42_am_rebuild_estimate(uint64 payload_bytes, uint64 multiplier)
{
    if (multiplier == 0)
    {
        return 0;
    }
    if (payload_bytes > UINT64_MAX / multiplier)
    {
        return UINT64_MAX;
    }
    return payload_bytes * multiplier;
}

void
ii42_am_rebuild_output_release(ii42_am_rebuild_output *output)
{
    if (output == NULL)
    {
        return;
    }

    if (output->doc_tids != NULL)
    {
        pfree(output->doc_tids);
    }
    if (output->index_bytes != NULL)
    {
        free(output->index_bytes);
    }
    if (output->segment_semantic_postings != NULL)
    {
        pfree(output->segment_semantic_postings);
    }
    if (output->segment_semantic_input_fingerprints != NULL)
    {
        pfree(output->segment_semantic_input_fingerprints);
    }
    if (output->index_valid)
    {
        ii42_index_free(&output->index);
    }
    memset(output, 0, sizeof(*output));
}

static uint64
ii42_am_rebuild_estimate_add(uint64 left, uint64 right)
{
    if (left > UINT64_MAX - right)
    {
        return UINT64_MAX;
    }
    return left + right;
}

static uint64
ii42_am_budget_headroom_limit(
    uint64 budget_bytes,
    uint64 numerator,
    uint64 denominator
)
{
    if (denominator == 0)
    {
        return 0;
    }
    if (budget_bytes > UINT64_MAX / numerator)
    {
        return budget_bytes;
    }
    return (budget_bytes * numerator) / denominator;
}

const char *
ii42_am_rebuild_builder_name(ii42_am_rebuild_builder builder)
{
    switch (builder)
    {
        case II42_AM_REBUILD_BUILDER_COMPACT:
            return "compact";
        case II42_AM_REBUILD_BUILDER_SPILL:
            return "spill";
        case II42_AM_REBUILD_BUILDER_SEMANTIC_STREAM:
            return "semantic_stream";
        case II42_AM_REBUILD_BUILDER_STANDARD:
        default:
            return "standard";
    }
}

bool
ii42_am_rebuild_memory_budget_choose(
    bool semantic_streaming,
    const ii42_am_rebuild_workload *workload,
    int rebuild_memory_budget_mb,
    int work_mem_kb,
    ii42_am_rebuild_builder *builder_out,
    uint64 *standard_estimated_bytes_out,
    uint64 *compact_estimated_bytes_out,
    uint64 *spill_estimated_bytes_out,
    uint64 *budget_bytes_out
)
{
    uint64 payload_bytes;
    uint64 standard_estimated_bytes;
    uint64 compact_estimated_bytes;
    uint64 spill_estimated_bytes;
    uint64 budget_bytes;
    uint64 standard_budget_limit;
    uint64 compact_budget_limit;
    bool standard_safe;
    bool compact_safe;

    if (builder_out != NULL)
    {
        *builder_out = semantic_streaming
            ? II42_AM_REBUILD_BUILDER_SEMANTIC_STREAM
            : II42_AM_REBUILD_BUILDER_STANDARD;
    }
    if (standard_estimated_bytes_out != NULL)
    {
        *standard_estimated_bytes_out = 0;
    }
    if (compact_estimated_bytes_out != NULL)
    {
        *compact_estimated_bytes_out = 0;
    }
    if (spill_estimated_bytes_out != NULL)
    {
        *spill_estimated_bytes_out = 0;
    }
    if (budget_bytes_out != NULL)
    {
        *budget_bytes_out = 0;
    }
    if (rebuild_memory_budget_mb <= 0 || workload == NULL)
    {
        return true;
    }

    budget_bytes = (uint64) rebuild_memory_budget_mb * 1024ULL * 1024ULL;
    if (budget_bytes_out != NULL)
    {
        *budget_bytes_out = budget_bytes;
    }
    if (semantic_streaming)
    {
        uint64 identity_workspace = ii42_am_rebuild_estimate(
            workload->identity_source_bytes,
            8
        );
        uint64 delta_workspace = ii42_am_rebuild_estimate(
            workload->mutation_bytes,
            4
        );
        uint64 sort_workspace = ii42_am_rebuild_estimate(
            (uint64) Max(work_mem_kb, 0),
            1024
        );

        /*
         * Incremental unified compaction retains several O(documents) maps:
         * source descriptors, liveness flags, lengths, build TIDs,
         * replacement TIDs, and semantic starts. Eight times persisted TID
         * bytes conservatively covers those arrays and allocator growth.
         * Decoded linked-L0 rows transiently coexist with their durable
         * payload; reserve four times raw mutation bytes for atoms, weights,
         * and maps.
         */
        spill_estimated_bytes = ii42_am_rebuild_estimate_add(
            identity_workspace,
            delta_workspace
        );
        spill_estimated_bytes = ii42_am_rebuild_estimate_add(
            spill_estimated_bytes,
            sort_workspace
        );
        spill_estimated_bytes = ii42_am_rebuild_estimate_add(
            spill_estimated_bytes,
            II42_AM_SEMANTIC_BUILD_FIXED_WORKSPACE_BYTES
        );
        if (spill_estimated_bytes_out != NULL)
        {
            *spill_estimated_bytes_out = spill_estimated_bytes;
        }
        return spill_estimated_bytes <= budget_bytes;
    }

    payload_bytes = workload->live_payload_bytes;
    /*
     * BM25 standard keeps raw docs, term stats, COO arrays, CSC arrays, and
     * serialized bytes live at overlapping points. Compact removes the
     * doc_terms/COO overlap. Spill moves term entries to PostgreSQL temp files
     * and streams publish, leaving final arrays as the main memory consumer.
     * SAE builds return above: posting pairs and impact-head starts spill for
     * every builder, so only document maps, work_mem, and bounded batch state
     * count toward backend memory admission.
     */
    standard_estimated_bytes = ii42_am_rebuild_estimate(
        payload_bytes,
        II42_AM_REBUILD_MEMORY_ESTIMATE_MULTIPLIER
    );
    compact_estimated_bytes = ii42_am_rebuild_estimate(
        payload_bytes,
        II42_AM_COMPACT_REBUILD_MEMORY_ESTIMATE_MULTIPLIER
    );
    spill_estimated_bytes = ii42_am_rebuild_estimate(
        payload_bytes,
        II42_AM_SPILL_REBUILD_MEMORY_ESTIMATE_MULTIPLIER
    );
    standard_safe =
        payload_bytes <= II42_AM_STANDARD_REBUILD_MAX_PAYLOAD_BYTES;
    compact_safe =
        payload_bytes <= II42_AM_COMPACT_REBUILD_MAX_PAYLOAD_BYTES;
    standard_budget_limit = ii42_am_budget_headroom_limit(
        budget_bytes,
        II42_AM_STANDARD_REBUILD_BUDGET_HEADROOM_NUM,
        II42_AM_STANDARD_REBUILD_BUDGET_HEADROOM_DEN
    );
    compact_budget_limit = ii42_am_budget_headroom_limit(
        budget_bytes,
        II42_AM_COMPACT_REBUILD_BUDGET_HEADROOM_NUM,
        II42_AM_COMPACT_REBUILD_BUDGET_HEADROOM_DEN
    );
    if (standard_estimated_bytes_out != NULL)
    {
        *standard_estimated_bytes_out = standard_estimated_bytes;
    }
    if (compact_estimated_bytes_out != NULL)
    {
        *compact_estimated_bytes_out = compact_estimated_bytes;
    }
    if (spill_estimated_bytes_out != NULL)
    {
        *spill_estimated_bytes_out = spill_estimated_bytes;
    }
    /*
     * Automatic rebuilds optimize for steady query service, not fastest build
     * time. The standard builder has the widest live-memory overlap, so it
     * needs substantial headroom below the configured budget. Compact is
     * safer but still keeps final arrays plus term entries live. Spill is the
     * only path allowed to use the full budget envelope.
     */
    if (standard_safe && standard_estimated_bytes <= standard_budget_limit)
    {
        return true;
    }
    /*
     * Compact still keeps its term-entry array in backend memory. Large
     * payloads can cross PostgreSQL's single-allocation cap even when the
     * coarse total-byte estimate appears to fit, so large rebuilds must go to
     * the spill builder.
     */
    if (compact_safe && compact_estimated_bytes <= compact_budget_limit)
    {
        if (builder_out != NULL)
        {
            *builder_out = II42_AM_REBUILD_BUILDER_COMPACT;
        }
        return true;
    }
    if (spill_estimated_bytes <= budget_bytes)
    {
        if (builder_out != NULL)
        {
            *builder_out = II42_AM_REBUILD_BUILDER_SPILL;
        }
        return true;
    }
    return false;
}
