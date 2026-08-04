#include "postgres.h"

#include <stdlib.h>

#include "catalog/storage.h"
#include "utils/memutils.h"

#include "ii42_am_build.h"
#include "ii42_am_meta.h"
#include "ii42_segment_pages.h"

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
#define II42_AM_REBUILD_ID_SHIFT 11U
#define II42_AM_REBUILD_SEGMENT_TARGET_BYTES \
    ((size_t) 1008 * 1024 * 1024)

StaticAssertDecl(
    II42_AM_REBUILD_SEGMENT_TARGET_BYTES < MaxAllocSize,
    "rebuild segment payloads must fit in one PostgreSQL allocation"
);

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

/* Prepare MAIN for one caller-serialized replacement publication. */
uint64
ii42_am_prepare_replacement_relation(Relation indexRelation)
{
    ii42_am_meta_page empty_meta;
    uint64 rebuild_count;

    memset(&empty_meta, 0, sizeof(empty_meta));
    empty_meta.magic = II42_AM_MAGIC;
    empty_meta.version = II42_AM_VERSION;
    empty_meta.page_kind = II42_AM_PAGE_META;

    rebuild_count = ii42_am_next_rebuild_count(indexRelation);
    RelationTruncate(indexRelation, 0);
    ii42_am_write_new_page(
        indexRelation,
        &empty_meta,
        sizeof(empty_meta)
    );
    return rebuild_count;
}

/* Publish one checked rebuild bundle after caller-owned fork setup. */
void
ii42_am_publish_replacement_segments(
    Relation indexRelation,
    ForkNumber fork_number,
    const ii42_am_rebuild_output *replacement,
    const uint8 contract_hash[II42_SEGMENT_CONTRACT_HASH_BYTES],
    uint16 cache_epoch,
    uint16 flags,
    uint64 rebuild_count
)
{
    struct ii42_am_segment_publish_cleanup
    {
        ii42_segment_manifest manifest;
        ii42_segment_query_contract query_contract;
        ii42_segment_payload payload;
        ii42_segment_payload *payloads;
        uint32 payload_count;
        ii42_document_version_record *versions;
    } *cleanup;
    ii42_segment_read_root root;
    uint64 manifest_id;
    uint64 first_segment_id;
    uint64 active_l0_segment_id;
    uint64 total_document_length = 0;
    ii42_status status;
    size_t document_index;

    if (replacement == NULL || !replacement->index_valid ||
        replacement->index.num_docs != replacement->num_docs ||
        (replacement->num_docs > 0 && replacement->doc_tids == NULL) ||
        (replacement->segment_sae &&
         replacement->segment_semantic_input_fingerprint_count !=
             replacement->num_docs) ||
        (replacement->segment_sae &&
         replacement->num_docs > 0 &&
         replacement->segment_semantic_input_fingerprints == NULL) ||
        (replacement->segment_semantic_posting_count > 0 &&
         replacement->segment_semantic_postings == NULL) ||
        (!replacement->segment_sae &&
         (replacement->segment_semantic_postings != NULL ||
          replacement->segment_semantic_posting_count != 0 ||
          replacement->segment_semantic_input_fingerprints != NULL ||
          replacement->segment_semantic_input_fingerprint_count != 0)) ||
        replacement->num_docs > UINT32_MAX ||
        rebuild_count == 0 ||
        rebuild_count > (UINT64_MAX >> II42_AM_REBUILD_ID_SHIFT))
    {
        ereport(ERROR, (errmsg("invalid ii42 convergent replacement")));
    }

    manifest_id =
        (rebuild_count << II42_AM_REBUILD_ID_SHIFT) | UINT64_C(1);
    first_segment_id = manifest_id + 1;
    active_l0_segment_id = first_segment_id;
    cleanup = palloc0(sizeof(*cleanup));
    ii42_segment_manifest_init(&cleanup->manifest);
    ii42_segment_query_contract_init(&cleanup->query_contract);
    ii42_segment_payload_init(&cleanup->payload);
    memset(&root, 0, sizeof(root));

    PG_TRY();
    {
        ii42_segment_manifest *manifest = &cleanup->manifest;
        const ii42_index *index = &replacement->index;

        manifest->manifest_id = manifest_id;
        manifest->max_sequence = replacement->num_docs;
        manifest->statistics_epoch = manifest_id;
        manifest->visible_document_count = replacement->num_docs;
        manifest->document_slot_count = replacement->num_docs;
        manifest->vocab_size = index->vocab_size;
        if (replacement->segment_sae)
        {
            manifest->flags |= II42_SEGMENT_MANIFEST_FLAG_SAE;
        }
        memcpy(
            manifest->contract_hash,
            contract_hash,
            sizeof(manifest->contract_hash)
        );
        if (manifest->vocab_size > 0)
        {
            manifest->doc_frequencies = calloc(
                manifest->vocab_size,
                sizeof(*manifest->doc_frequencies)
            );
            if (manifest->doc_frequencies == NULL)
            {
                ereport(ERROR, (errmsg("out of memory")));
            }
            /*
             * An empty numeric index can retain its synthetic empty-token
             * vocabulary while omitting exact-stat arrays. Its document
             * frequencies are all zero, which calloc already materialized.
             */
            if (index->doc_frequencies != NULL)
            {
                memcpy(
                    manifest->doc_frequencies,
                    index->doc_frequencies,
                    (size_t) manifest->vocab_size *
                        sizeof(*manifest->doc_frequencies)
                );
            }
            for (size_t posting_index = 0;
                 posting_index <
                     replacement->segment_semantic_posting_count;
                 posting_index++)
            {
                const ii42_segment_semantic_posting *posting =
                    &replacement->segment_semantic_postings[
                        posting_index
                    ];

                if (posting->term_id >= manifest->vocab_size ||
                    posting->document_slot >= replacement->num_docs ||
                    manifest->doc_frequencies[posting->term_id] ==
                        UINT32_MAX)
                {
                    ereport(
                        ERROR,
                        (errmsg(
                            "invalid ii42 replacement semantic posting"
                        ))
                    );
                }
                manifest->doc_frequencies[posting->term_id]++;
            }
        }
        if (replacement->num_docs > 0)
        {
            cleanup->versions = palloc0(
                replacement->num_docs * sizeof(*cleanup->versions)
            );

            for (document_index = 0;
                 document_index < replacement->num_docs;
                 document_index++)
            {
                const ItemPointerData *tid =
                    &replacement->doc_tids[document_index];
                ii42_document_version_record *version =
                    &cleanup->versions[document_index];

                if (!ItemPointerIsValid(tid))
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid ii42 replacement tuple identity"))
                    );
                }
                version->document_slot = document_index;
                version->born_sequence = document_index + 1;
                version->heap_block = ItemPointerGetBlockNumber(tid);
                version->heap_offset = ItemPointerGetOffsetNumber(tid);
                version->document_length = index->doc_lengths[document_index];
                version->flags = II42_DOCUMENT_VERSION_FLAG_FROZEN_XID;
                if (replacement->segment_sae)
                {
                    version->flags |=
                        II42_DOCUMENT_VERSION_FLAG_SEMANTIC_COMPLETE;
                    memcpy(
                        version->semantic_input_fingerprint,
                        &replacement->
                            segment_semantic_input_fingerprints[
                                document_index *
                                II42_DOCUMENT_FINGERPRINT_BYTES
                            ],
                        sizeof(
                            version->semantic_input_fingerprint
                        )
                    );
                    if (ii42_document_fingerprint_is_zero(
                            version->semantic_input_fingerprint))
                    {
                        ereport(
                            ERROR,
                            (
                                errmsg(
                                    "invalid ii42 semantic input "
                                    "fingerprint"
                                ),
                                errdetail(
                                    "Document slot %zu has an all-zero "
                                    "fingerprint.",
                                    document_index
                                )
                            )
                        );
                    }
                }
                if (UINT64_MAX - total_document_length <
                    version->document_length)
                {
                    ereport(
                        ERROR,
                        (errmsg(
                            "ii42 replacement document length overflow"
                        ))
                    );
                }
                total_document_length += version->document_length;
            }

            status = ii42_segment_payload_build_lexical(
                index,
                first_segment_id,
                0,
                cleanup->versions,
                replacement->num_docs,
                &cleanup->payload
            );
            if (status != II42_OK)
            {
                ereport(
                    ERROR,
                    (
                        errmsg("failed to build ii42 lexical segment"),
                        errdetail(
                            "Validation failed: %s.",
                            ii42_strerror(status)
                        )
                    )
                );
            }
            if (replacement->segment_semantic_posting_count > 0)
            {
                status = ii42_segment_payload_attach_semantic(
                    &cleanup->payload,
                    replacement->segment_semantic_postings,
                    replacement->segment_semantic_posting_count,
                    NULL,
                    0
                );
                if (status != II42_OK)
                {
                    ereport(
                        ERROR,
                        (
                            errmsg(
                                "failed to attach ii42 semantic postings"
                            ),
                            errdetail(
                                "Validation failed: %s.",
                                ii42_strerror(status)
                            )
                        )
                    );
                }
            }
            status = ii42_segment_payload_partition_contiguous(
                &cleanup->payload,
                first_segment_id,
                II42_AM_REBUILD_SEGMENT_TARGET_BYTES,
                &cleanup->payloads,
                &cleanup->payload_count
            );
            if (status != II42_OK || cleanup->payload_count == 0)
            {
                ereport(
                    ERROR,
                    (
                        errmsg("failed to partition ii42 rebuild payload"),
                        errdetail(
                            "Validation failed: %s.",
                            ii42_strerror(status)
                        )
                    )
                );
            }
            if (cleanup->payload_count >
                II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM)
            {
                ereport(
                    ERROR,
                    (
                        errmsg(
                            "ii42 rebuild requires too many initial "
                            "segments"
                        ),
                        errdetail(
                            "The rebuild produced %u segments, but the "
                            "term directory supports at most %u extents "
                            "per term.",
                            cleanup->payload_count,
                            II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM
                        )
                    )
                );
            }
            manifest->segment_count = cleanup->payload_count;
            manifest->segments = calloc(
                manifest->segment_count,
                sizeof(*manifest->segments)
            );
            if (manifest->segments == NULL)
            {
                ereport(ERROR, (errmsg("out of memory")));
            }
            for (uint32 payload_index = 0;
                 payload_index < cleanup->payload_count;
                 payload_index++)
            {
                const ii42_segment_payload *payload =
                    &cleanup->payloads[payload_index];
                ii42_segment_descriptor *segment =
                    &manifest->segments[payload_index];
                uint64 segment_document_length = 0;

                segment->segment_id = payload->segment_id;
                segment->min_sequence =
                    (uint64) payload->document_id_base + 1;
                segment->max_sequence =
                    (uint64) payload->document_id_base +
                    payload->local_document_count;
                segment->document_count = payload->local_document_count;
                segment->first_document_slot =
                    payload->document_id_base;
                segment->document_slot_count =
                    payload->local_document_count;
                segment->posting_count = payload->posting_count;
                segment->semantic_state_count =
                    payload->semantic_state_count;
                segment->flags =
                    II42_SEGMENT_FLAG_SEALED |
                    II42_SEGMENT_FLAG_LEXICAL;
                if (replacement->segment_sae)
                {
                    segment->flags |= II42_SEGMENT_FLAG_SEMANTIC;
                }
                for (uint32 version_index = 0;
                     version_index < payload->version_count;
                     version_index++)
                {
                    segment_document_length +=
                        payload->versions[version_index].document_length;
                }
                segment->total_document_length = segment_document_length;
            }
            active_l0_segment_id =
                first_segment_id + cleanup->payload_count;
        }
        manifest->total_document_length = total_document_length;
        status = ii42_segment_query_contract_build(
            index,
            manifest,
            &cleanup->query_contract
        );
        if (status != II42_OK)
        {
            ereport(
                ERROR,
                (
                    errmsg("failed to build ii42 segment query contract"),
                    errdetail(
                        "Validation failed: %s.",
                        ii42_strerror(status)
                    )
                )
            );
        }
        ii42_segment_pages_write_sealed_bundle_fork(
            indexRelation,
            fork_number,
            manifest,
            &cleanup->query_contract,
            manifest->segment_count == 0 ? NULL : cleanup->payloads,
            manifest->segment_count,
            active_l0_segment_id,
            manifest->max_sequence + 1,
            &root
        );
        ii42_am_publish_rebuild_meta(
            indexRelation,
            fork_number,
            &root,
            replacement->source_type,
            (uint32) replacement->num_docs,
            cache_epoch,
            flags,
            rebuild_count
        );
    }
    PG_FINALLY();
    {
        if (cleanup->versions != NULL)
        {
            pfree(cleanup->versions);
        }
        if (cleanup->payloads != NULL)
        {
            for (uint32 payload_index = 0;
                 payload_index < cleanup->payload_count;
                 payload_index++)
            {
                ii42_segment_payload_free(
                    &cleanup->payloads[payload_index]
                );
            }
            free(cleanup->payloads);
        }
        ii42_segment_payload_free(&cleanup->payload);
        ii42_segment_query_contract_free(&cleanup->query_contract);
        ii42_segment_manifest_free(&cleanup->manifest);
        pfree(cleanup);
    }
    PG_END_TRY();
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
        uint64 identity_workspace = ii42_u64_saturating_mul(
            workload->identity_source_bytes,
            8
        );
        uint64 delta_workspace = ii42_u64_saturating_mul(
            workload->mutation_bytes,
            4
        );
        uint64 sort_workspace = ii42_u64_saturating_mul(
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
        spill_estimated_bytes = ii42_u64_saturating_add(
            identity_workspace,
            delta_workspace
        );
        spill_estimated_bytes = ii42_u64_saturating_add(
            spill_estimated_bytes,
            sort_workspace
        );
        spill_estimated_bytes = ii42_u64_saturating_add(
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
    standard_estimated_bytes = ii42_u64_saturating_mul(
        payload_bytes,
        II42_AM_REBUILD_MEMORY_ESTIMATE_MULTIPLIER
    );
    compact_estimated_bytes = ii42_u64_saturating_mul(
        payload_bytes,
        II42_AM_COMPACT_REBUILD_MEMORY_ESTIMATE_MULTIPLIER
    );
    spill_estimated_bytes = ii42_u64_saturating_mul(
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
