#ifndef II42_AM_BUILD_H
#define II42_AM_BUILD_H

#include "postgres.h"

typedef enum ii42_am_rebuild_builder
{
    II42_AM_REBUILD_BUILDER_STANDARD = 0,
    II42_AM_REBUILD_BUILDER_COMPACT,
    II42_AM_REBUILD_BUILDER_SPILL,
    II42_AM_REBUILD_BUILDER_SEMANTIC_STREAM
} ii42_am_rebuild_builder;

typedef struct ii42_am_rebuild_workload
{
    uint64 live_payload_bytes;
    uint64 identity_source_bytes;
    uint64 mutation_bytes;
} ii42_am_rebuild_workload;

bool ii42_am_rebuild_memory_budget_choose(
    bool semantic_streaming,
    const ii42_am_rebuild_workload *workload,
    int rebuild_memory_budget_mb,
    int work_mem_kb,
    ii42_am_rebuild_builder *builder_out,
    uint64 *standard_estimated_bytes_out,
    uint64 *compact_estimated_bytes_out,
    uint64 *spill_estimated_bytes_out,
    uint64 *budget_bytes_out
);

const char *ii42_am_rebuild_builder_name(
    ii42_am_rebuild_builder builder
);

#endif
