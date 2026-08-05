#include "postgres.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "utils/elog.h"
#include "utils/memutils.h"

#include "ii42_page_query.h"

#define II42_PAGE_QUERY_MATERIALIZATION_LIMIT \
    (UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024))

typedef struct ii42_page_query_l0_build_event
{
    ii42_l0_record_kind kind;
    uint64 sequence;
    uint64 document_slot;
    uint32 document_length;
    uint32 heap_block;
    uint16 heap_offset;
} ii42_page_query_l0_build_event;

typedef struct ii42_page_query_l0_build_contribution
{
    uint32 document_slot;
    ii42_page_query_l0_contribution contribution;
} ii42_page_query_l0_build_contribution;

typedef struct ii42_page_query_l0_build_document
{
    uint32 document_slot;
    uint32 document_length;
    uint64 born_sequence;
    uint64 initial_retirement_sequence;
    uint32 heap_block;
    uint16 heap_offset;
    uint64 immutable_last_sequence;
    uint64 last_applied_sequence;
    ii42_l0_record_kind last_applied_kind;
    bool initial_live;
    bool live;
    bool visible_event;
    bool shadows_immutable;
    bool l0_placeholder;
} ii42_page_query_l0_build_document;

typedef struct ii42_page_query_l0_build
{
    Relation index_relation;
    const ii42_segment_query_context *context;
    const ii42_page_query_l0_input *input;
    uint32 expected_record_count;
    uint32 record_index;
    uint32 *record_xids;
    uint8 *visibility;
    uint32 *upsert_slots;
    size_t upsert_count;
    ii42_page_query_l0_build_event *events;
    size_t event_count;
    ii42_page_query_l0_build_contribution *contributions;
    size_t contribution_count;
    size_t contribution_capacity;
    size_t *query_token_lengths;
    uint32 max_numeric_term_plus_one;
    uint32 max_semantic_term_plus_one;
    bool snapshot_sensitive;
} ii42_page_query_l0_build;

typedef struct ii42_page_query_term
{
    ii42_segment_query_term_plan plan;
    float query_weight;
    uint32 query_index;
    uint32 immutable_live_document_frequency;
    uint32 live_document_frequency;
    uint32 first_cursor;
    uint32 cursor_count;
    double idf;
    float nonoccurrence;
    bool lexical_neutral_seen;
    bool lexical_impact_seen;
} ii42_page_query_term;

typedef struct ii42_page_query_cursor
{
    uint32 term_index;
    uint32 run_index;
    uint32 block_index;
    uint32 posting_index;
    uint32 previous_document_slot;
    bool have_previous_document;
    bool exhausted;
    ii42_segment_query_block block;
} ii42_page_query_cursor;

typedef struct ii42_page_query_block_cursor
{
    ii42_posting_block_record record;
    uint32 term_index;
    uint32 run_index;
    uint32 block_index;
    uint32 previous_block_id;
    bool have_previous_block;
    bool exhausted;
} ii42_page_query_block_cursor;

typedef struct ii42_page_query_warmup_block
{
    size_t snapshot_offset;
    uint32 block_id;
    float upper_bound;
    bool scored;
} ii42_page_query_warmup_block;

typedef struct ii42_page_query_cleanup
{
    ii42_page_query_term *terms;
    ii42_page_query_cursor *cursors;
    ii42_page_query_block_cursor *block_cursors;
    ii42_page_query_warmup_block *warmup_blocks;
    ii42_page_query_block_cursor *warmup_cursor_snapshots;
    size_t warmup_block_count;
    size_t warmup_block_capacity;
    uint32 *query_term_map;
    ii42_segment_query_term *materialized_terms;
    uint32 *materialized_block_ids;
    size_t materialized_term_count;
    size_t materialized_block_count;
    bool *projection_document_seen;
    ii42_segment_query_document_block document_block;
    ii42_topk_accumulator accumulator;
} ii42_page_query_cleanup;

typedef struct ii42_page_query_zero_candidate
{
    uint64 born_sequence;
    uint32 document_slot;
} ii42_page_query_zero_candidate;

static bool
ii42_page_query_document_is_live(
    const ii42_document_cow_record *record
)
{
    return record != NULL &&
        (record->version.flags &
         II42_DOCUMENT_VERSION_FLAG_ABORTED_HOLE) == 0 &&
        record->retirement.retirement_sequence == 0;
}

void
ii42_page_query_l0_projection_init(
    ii42_page_query_l0_projection *projection
)
{
    if (projection != NULL)
    {
        memset(projection, 0, sizeof(*projection));
    }
}

void
ii42_page_query_l0_projection_free(
    ii42_page_query_l0_projection *projection
)
{
    if (projection == NULL)
    {
        return;
    }
    if (projection->contributions != NULL)
    {
        pfree(projection->contributions);
    }
    if (projection->documents != NULL)
    {
        pfree(projection->documents);
    }
    if (projection->terms != NULL)
    {
        pfree(projection->terms);
    }
    memset(projection, 0, sizeof(*projection));
}

static int
ii42_page_query_cmp_u32(const void *left, const void *right)
{
    uint32 left_value = *((const uint32 *) left);
    uint32 right_value = *((const uint32 *) right);

    if (left_value < right_value)
    {
        return -1;
    }
    return left_value > right_value;
}

static int
ii42_page_query_cmp_l0_contribution(
    const void *left,
    const void *right
)
{
    const ii42_page_query_l0_build_contribution *left_value = left;
    const ii42_page_query_l0_build_contribution *right_value = right;

    if (left_value->document_slot != right_value->document_slot)
    {
        return left_value->document_slot < right_value->document_slot
            ? -1
            : 1;
    }
    if (left_value->contribution.query_index !=
        right_value->contribution.query_index)
    {
        return left_value->contribution.query_index <
            right_value->contribution.query_index
            ? -1
            : 1;
    }
    if (left_value->contribution.kind != right_value->contribution.kind)
    {
        return left_value->contribution.kind < right_value->contribution.kind
            ? -1
            : 1;
    }
    return 0;
}

static ii42_page_query_l0_build_document *
ii42_page_query_find_build_document(
    ii42_page_query_l0_build_document *documents,
    size_t document_count,
    uint32 document_slot
)
{
    size_t low = 0;
    size_t high = document_count;

    while (low < high)
    {
        size_t middle = low + (high - low) / 2;

        if (documents[middle].document_slot < document_slot)
        {
            low = middle + 1;
        }
        else
        {
            high = middle;
        }
    }
    if (low >= document_count ||
        documents[low].document_slot != document_slot)
    {
        return NULL;
    }
    return &documents[low];
}

const ii42_page_query_l0_document *
ii42_page_query_l0_find_document(
    const ii42_page_query_l0_projection *projection,
    uint32 document_slot
)
{
    size_t low = 0;
    size_t high;

    if (projection == NULL || projection->documents == NULL)
    {
        return NULL;
    }
    high = projection->document_count;
    while (low < high)
    {
        size_t middle = low + (high - low) / 2;

        if (projection->documents[middle].document_slot < document_slot)
        {
            low = middle + 1;
        }
        else
        {
            high = middle;
        }
    }
    if (low >= projection->document_count ||
        projection->documents[low].document_slot != document_slot)
    {
        return NULL;
    }
    return &projection->documents[low];
}

static void
ii42_page_query_l0_reserve_contributions(
    ii42_page_query_l0_build *build,
    size_t additional
)
{
    size_t required;
    size_t capacity;
    Size bytes;

    if (additional > SIZE_MAX - build->contribution_count)
    {
        ereport(ERROR, (errmsg("ii42 query L0 projection is too large")));
    }
    required = build->contribution_count + additional;
    if (required <= build->contribution_capacity)
    {
        return;
    }
    capacity = build->contribution_capacity > 0
        ? build->contribution_capacity
        : 16;
    while (capacity < required)
    {
        if (capacity > SIZE_MAX / 2)
        {
            capacity = required;
            break;
        }
        capacity *= 2;
    }
    if (capacity > MaxAllocSize / sizeof(*build->contributions))
    {
        ereport(ERROR, (errmsg("ii42 query L0 projection is too large")));
    }
    bytes = (Size) capacity * sizeof(*build->contributions);
    build->contributions = build->contributions == NULL
        ? palloc(bytes)
        : repalloc(build->contributions, bytes);
    build->contribution_capacity = capacity;
}

static void
ii42_page_query_l0_append_contribution(
    ii42_page_query_l0_build *build,
    uint32 document_slot,
    uint32 query_index,
    ii42_posting_extent_kind kind,
    ii42_posting_value value
)
{
    ii42_page_query_l0_build_contribution *contribution;

    ii42_page_query_l0_reserve_contributions(build, 1);
    contribution = &build->contributions[build->contribution_count++];
    memset(contribution, 0, sizeof(*contribution));
    contribution->document_slot = document_slot;
    contribution->contribution.query_index = query_index;
    contribution->contribution.kind = kind;
    contribution->contribution.value = value;
}

static void
ii42_page_query_l0_validate_record(
    const ii42_page_query_l0_build *build,
    const ii42_l0_record_view *record
)
{
    bool upsert_encoding_valid;

    if (build == NULL || record == NULL ||
        record->document_slot >= build->context->root.next_document_slot ||
        record->document_slot > UINT32_MAX)
    {
        ereport(ERROR, (errmsg("invalid ii42 query L0 record")));
    }
    upsert_encoding_valid = build->input->numeric_source
        ? record->term_encoding == II42_L0_TERM_ENCODING_NUMERIC
        : record->term_encoding == II42_L0_TERM_ENCODING_UTF8;
    if ((record->kind == II42_L0_RECORD_UPSERT &&
         !upsert_encoding_valid) ||
        (record->kind == II42_L0_RECORD_RETIRE &&
         record->term_encoding != II42_L0_TERM_ENCODING_NONE) ||
        (record->kind == II42_L0_RECORD_SEMANTIC_COMPLETE &&
         record->term_encoding != II42_L0_TERM_ENCODING_NUMERIC) ||
        (record->kind == II42_L0_RECORD_SEMANTIC_QUARANTINE &&
         record->term_encoding != II42_L0_TERM_ENCODING_NONE) ||
        (record->kind != II42_L0_RECORD_UPSERT &&
         record->kind != II42_L0_RECORD_RETIRE &&
         record->kind != II42_L0_RECORD_SEMANTIC_COMPLETE &&
         record->kind != II42_L0_RECORD_SEMANTIC_QUARANTINE))
    {
        ereport(ERROR, (errmsg("invalid ii42 query L0 record kind")));
    }
}

static void
ii42_page_query_l0_collect_xid(
    void *context,
    const ii42_l0_record_view *record
)
{
    ii42_page_query_l0_build *build = context;

    if (build == NULL || build->record_index >= build->expected_record_count)
    {
        ereport(ERROR, (errmsg("invalid ii42 query L0 record count")));
    }
    ii42_page_query_l0_validate_record(build, record);
    build->record_xids[build->record_index++] = record->record_xid;
    if (record->kind == II42_L0_RECORD_UPSERT)
    {
        build->upsert_slots[build->upsert_count++] =
            (uint32) record->document_slot;
    }
}

static bool
ii42_page_query_l0_atom_matches(
    const ii42_page_query_l0_build *build,
    const ii42_l0_lexical_atom *atom,
    size_t query_index
)
{
    if (build->input->numeric_source)
    {
        return atom->term_id == build->input->query_ids[query_index];
    }
    if (build->input->query_prefixes != NULL &&
        build->input->query_prefixes[query_index])
    {
        return atom->term_bytes_len >=
                build->query_token_lengths[query_index] &&
            memcmp(
                atom->term_bytes,
                build->input->query_tokens[query_index],
                build->query_token_lengths[query_index]
            ) == 0;
    }
    return atom->term_bytes_len == build->query_token_lengths[query_index] &&
        memcmp(
            atom->term_bytes,
            build->input->query_tokens[query_index],
            atom->term_bytes_len
        ) == 0;
}

static void
ii42_page_query_l0_collect_visible(
    void *context,
    const ii42_l0_record_view *record
)
{
    ii42_page_query_l0_build *build = context;
    ii42_page_query_l0_build_event *event;
    uint8 visibility;

    if (build == NULL || build->record_index >= build->expected_record_count ||
        build->record_xids[build->record_index] != record->record_xid)
    {
        ereport(ERROR, (errmsg("ii42 query L0 stream changed during read")));
    }
    ii42_page_query_l0_validate_record(build, record);
    visibility = build->visibility[build->record_index++];
    if ((visibility &
         ~(II42_PAGE_QUERY_L0_VISIBILITY_INCLUDE |
           II42_PAGE_QUERY_L0_VISIBILITY_SNAPSHOT_SENSITIVE)) != 0)
    {
        ereport(ERROR, (errmsg("invalid ii42 query L0 visibility state")));
    }
    if ((visibility &
         II42_PAGE_QUERY_L0_VISIBILITY_SNAPSHOT_SENSITIVE) != 0)
    {
        build->snapshot_sensitive = true;
    }
    if ((visibility & II42_PAGE_QUERY_L0_VISIBILITY_INCLUDE) == 0)
    {
        return;
    }
    event = &build->events[build->event_count++];
    memset(event, 0, sizeof(*event));
    event->kind = record->kind;
    event->sequence = record->sequence;
    event->document_slot = record->document_slot;
    event->document_length = record->document_length;
    event->heap_block = record->heap_block;
    event->heap_offset = record->heap_offset;

    if (record->kind == II42_L0_RECORD_UPSERT)
    {
        ii42_l0_lexical_atom *atoms = NULL;
        ii42_status status;

        if (record->atom_count > MaxAllocSize / sizeof(*atoms))
        {
            ereport(ERROR, (errmsg("ii42 query L0 atom record is too large")));
        }
        if (record->atom_count > 0)
        {
            atoms = palloc(sizeof(*atoms) * (Size) record->atom_count);
        }
        status = ii42_l0_record_view_decode_atoms(
            record,
            atoms,
            record->atom_count
        );
        if (status != II42_OK)
        {
            ereport(
                ERROR,
                (
                    errmsg("failed to decode ii42 query L0 atoms"),
                    errdetail("Validation failed: %s.", ii42_strerror(status))
                )
            );
        }
        for (uint32 atom_index = 0;
             atom_index < record->atom_count;
             atom_index++)
        {
            ii42_posting_value value;

            if (build->input->numeric_source)
            {
                if (atoms[atom_index].term_id == UINT32_MAX)
                {
                    ereport(ERROR, (errmsg("ii42 query L0 term is too large")));
                }
                build->max_numeric_term_plus_one = Max(
                    build->max_numeric_term_plus_one,
                    atoms[atom_index].term_id + 1
                );
            }
            value.term_frequency = atoms[atom_index].term_frequency;
            for (size_t query_index = 0;
                 query_index < build->input->query_len;
                 query_index++)
            {
                if (ii42_page_query_l0_atom_matches(
                        build,
                        &atoms[atom_index],
                        query_index))
                {
                    ii42_page_query_l0_append_contribution(
                        build,
                        (uint32) record->document_slot,
                        (uint32) query_index,
                        II42_POSTING_EXTENT_LEXICAL_NEUTRAL,
                        value
                    );
                }
            }
        }
        if (atoms != NULL)
        {
            pfree(atoms);
        }
    }
    else if (record->kind == II42_L0_RECORD_SEMANTIC_COMPLETE)
    {
        ii42_l0_semantic_atom *atoms = NULL;
        ii42_status status;

        if (record->atom_count > MaxAllocSize / sizeof(*atoms))
        {
            ereport(
                ERROR,
                (errmsg("ii42 query semantic L0 record is too large"))
            );
        }
        if (record->atom_count > 0)
        {
            atoms = palloc(sizeof(*atoms) * (Size) record->atom_count);
        }
        status = ii42_l0_record_view_decode_semantic_atoms(
            record,
            atoms,
            record->atom_count
        );
        if (status != II42_OK)
        {
            ereport(
                ERROR,
                (
                    errmsg("failed to decode ii42 query semantic L0 atoms"),
                    errdetail("Validation failed: %s.", ii42_strerror(status))
                )
            );
        }
        for (uint32 atom_index = 0;
             atom_index < record->atom_count;
             atom_index++)
        {
            ii42_posting_value value;

            if (atoms[atom_index].term_id == UINT32_MAX)
            {
                ereport(ERROR, (errmsg("ii42 semantic L0 term is too large")));
            }
            build->max_semantic_term_plus_one = Max(
                build->max_semantic_term_plus_one,
                atoms[atom_index].term_id + 1
            );
            value.impact = atoms[atom_index].impact;
            for (size_t query_index = 0;
                 query_index < build->input->query_len;
                 query_index++)
            {
                if (build->input->query_ids != NULL &&
                    atoms[atom_index].term_id ==
                        build->input->query_ids[query_index])
                {
                    ii42_page_query_l0_append_contribution(
                        build,
                        (uint32) record->document_slot,
                        (uint32) query_index,
                        II42_POSTING_EXTENT_SEMANTIC_IMPACT,
                        value
                    );
                }
            }
        }
        if (atoms != NULL)
        {
            pfree(atoms);
        }
    }
}

void
ii42_page_query_build_l0_projection(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_input *input,
    ii42_page_query_l0_visibility_resolver visibility_resolver,
    void *visibility_context,
    ii42_page_query_l0_projection *projection_out
)
{
    ii42_page_query_l0_projection projection;
    ii42_page_query_l0_build build;
    ii42_page_query_l0_build_document *documents = NULL;
    uint32 *document_slots = NULL;
    size_t document_slot_count = 0;
    size_t document_count = 0;
    uint64 visible_document_count;
    uint64 total_document_length;
    uint64 old_document_count;
    MemoryContext output_context;
    MemoryContext temporary_context;
    MemoryContext old_context;
    ii42_l0_visit_stats first_stats;
    ii42_l0_visit_stats second_stats;

    if (index_relation == NULL || context == NULL || input == NULL ||
        projection_out == NULL || input->query_len > UINT32_MAX ||
        context->root.next_document_slot > UINT32_MAX ||
        (input->query_len > 0 && input->numeric_source &&
         input->query_ids == NULL) ||
        (input->query_len > 0 && !input->numeric_source &&
         input->query_tokens == NULL))
    {
        ereport(ERROR, (errmsg("invalid ii42 query L0 projection request")));
    }
    if (context->root.pending_l0.record_count >
        UINT32_MAX - context->root.active_l0.record_count)
    {
        ereport(ERROR, (errmsg("ii42 query L0 record count is too large")));
    }

    ii42_page_query_l0_projection_init(&projection);
    memset(&build, 0, sizeof(build));
    memset(&first_stats, 0, sizeof(first_stats));
    memset(&second_stats, 0, sizeof(second_stats));
    build.index_relation = index_relation;
    build.context = context;
    build.input = input;
    build.expected_record_count = context->root.pending_l0.record_count +
        context->root.active_l0.record_count;
    output_context = CurrentMemoryContext;
    temporary_context = AllocSetContextCreate(
        output_context,
        "ii42 page query L0 projection",
        ALLOCSET_SMALL_SIZES
    );
    old_context = MemoryContextSwitchTo(temporary_context);

    PG_TRY();
    {
        if (!input->numeric_source && input->query_len > 0)
        {
            build.query_token_lengths = palloc(
                sizeof(*build.query_token_lengths) * input->query_len
            );
            for (size_t query_index = 0;
                 query_index < input->query_len;
                 query_index++)
            {
                if (input->query_tokens[query_index] == NULL)
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid ii42 query L0 token"))
                    );
                }
                build.query_token_lengths[query_index] =
                    strlen(input->query_tokens[query_index]);
            }
        }
        if (build.expected_record_count > 0)
        {
            Size record_bytes;

            if (visibility_resolver == NULL ||
                build.expected_record_count >
                    MaxAllocSize / sizeof(*build.record_xids) ||
                build.expected_record_count >
                    MaxAllocSize / sizeof(*build.events) ||
                build.expected_record_count >
                    MaxAllocSize / sizeof(*build.upsert_slots))
            {
                ereport(
                    ERROR,
                    (errmsg("ii42 query L0 projection is too large"))
                );
            }
            record_bytes = (Size) build.expected_record_count;
            build.record_xids = palloc(
                sizeof(*build.record_xids) * record_bytes
            );
            build.visibility = palloc0(
                sizeof(*build.visibility) * record_bytes
            );
            build.upsert_slots = palloc(
                sizeof(*build.upsert_slots) * record_bytes
            );
            build.events = palloc(
                sizeof(*build.events) * record_bytes
            );

            ii42_segment_pages_visit_l0_records(
                index_relation,
                &context->root,
                true,
                true,
                ii42_page_query_l0_collect_xid,
                &build,
                &first_stats
            );
            if (build.record_index != build.expected_record_count ||
                first_stats.record_count != build.expected_record_count)
            {
                ereport(
                    ERROR,
                    (errmsg("invalid ii42 query L0 record closure"))
                );
            }
            visibility_resolver(
                visibility_context,
                build.record_xids,
                build.visibility,
                build.expected_record_count
            );
            build.record_index = 0;
            ii42_segment_pages_visit_l0_records(
                index_relation,
                &context->root,
                true,
                true,
                ii42_page_query_l0_collect_visible,
                &build,
                &second_stats
            );
            if (build.record_index != build.expected_record_count ||
                second_stats.record_count != first_stats.record_count ||
                second_stats.page_count != first_stats.page_count ||
                second_stats.payload_bytes != first_stats.payload_bytes)
            {
                ereport(
                    ERROR,
                    (errmsg("ii42 query L0 stream changed during projection"))
                );
            }
        }

        old_document_count = context->manifest.document_slot_count;
        if (build.upsert_count > 1)
        {
            qsort(
                build.upsert_slots,
                build.upsert_count,
                sizeof(*build.upsert_slots),
                ii42_page_query_cmp_u32
            );
        }
        {
            uint64 tail_document_count = 0;

            for (size_t upsert_index = 0;
                 upsert_index < build.upsert_count;
                 upsert_index++)
            {
                uint32 document_slot = build.upsert_slots[upsert_index];

                if (upsert_index > 0 &&
                    build.upsert_slots[upsert_index - 1] == document_slot)
                {
                    ereport(
                        ERROR,
                        (errmsg("duplicate ii42 query L0 upsert"))
                    );
                }
                if ((uint64) document_slot < old_document_count)
                {
                    continue;
                }
                if ((uint64) document_slot !=
                    old_document_count + tail_document_count)
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid ii42 query L0 tail document range"))
                    );
                }
                tail_document_count++;
            }
            if (old_document_count + tail_document_count !=
                context->root.next_document_slot)
            {
                ereport(
                    ERROR,
                    (errmsg("invalid ii42 query L0 document high water"))
                );
            }
        }
        if (build.max_semantic_term_plus_one > Max(
                context->manifest.vocab_size,
                build.max_numeric_term_plus_one))
        {
            ereport(ERROR, (errmsg("invalid ii42 semantic L0 term")));
        }

        if (build.event_count > SIZE_MAX - build.upsert_count ||
            build.event_count + build.upsert_count >
                MaxAllocSize / sizeof(*document_slots))
        {
            ereport(ERROR, (errmsg("ii42 query L0 document set is too large")));
        }
        document_slot_count = build.event_count + build.upsert_count;
        if (document_slot_count > 0)
        {
            document_slots = palloc(
                sizeof(*document_slots) * document_slot_count
            );
        }
        for (size_t event_index = 0;
             event_index < build.event_count;
             event_index++)
        {
            document_slots[event_index] =
                (uint32) build.events[event_index].document_slot;
        }
        if (build.upsert_count > 0)
        {
            memcpy(
                document_slots + build.event_count,
                build.upsert_slots,
                sizeof(*document_slots) * build.upsert_count
            );
        }
        if (document_slot_count > 1)
        {
            qsort(
                document_slots,
                document_slot_count,
                sizeof(*document_slots),
                ii42_page_query_cmp_u32
            );
        }
        for (size_t slot_index = 0;
             slot_index < document_slot_count;
             slot_index++)
        {
            if (slot_index == 0 ||
                document_slots[slot_index - 1] != document_slots[slot_index])
            {
                document_slots[document_count++] =
                    document_slots[slot_index];
            }
        }
        if (document_count > 0)
        {
            documents = palloc0(sizeof(*documents) * document_count);
        }
        for (size_t document_index = 0;
             document_index < document_count;
             document_index++)
        {
            ii42_page_query_l0_build_document *document =
                &documents[document_index];

            document->document_slot = document_slots[document_index];
            if ((uint64) document->document_slot < old_document_count)
            {
                ii42_document_cow_record record;

                ii42_segment_pages_load_document_record(
                    index_relation,
                    &context->root,
                    &context->manifest,
                    document->document_slot,
                    &record
                );
                if (record.version.document_slot != document->document_slot)
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid ii42 query L0 document record"))
                    );
                }
                document->initial_live =
                    ii42_page_query_document_is_live(&record);
                document->live = document->initial_live;
                document->document_length = record.version.document_length;
                document->born_sequence = record.version.born_sequence;
                document->initial_retirement_sequence =
                    record.retirement.retirement_sequence;
                document->heap_block = record.version.heap_block;
                document->heap_offset = record.version.heap_offset;
                document->immutable_last_sequence =
                    ii42_document_cow_record_last_sequence(&record);
                document->l0_placeholder =
                    ii42_document_cow_record_is_l0_owned(&record) &&
                    (record.version.flags &
                     II42_DOCUMENT_VERSION_FLAG_ABORTED_HOLE) != 0;
            }
        }
        for (size_t upsert_index = 0;
             upsert_index < build.upsert_count;
             upsert_index++)
        {
            ii42_page_query_l0_build_document *document =
                ii42_page_query_find_build_document(
                    documents,
                    document_count,
                    build.upsert_slots[upsert_index]
                );

            if (document == NULL || document->initial_live)
            {
                ereport(ERROR, (errmsg("invalid ii42 query L0 upsert slot")));
            }
        }

        visible_document_count = context->manifest.visible_document_count;
        total_document_length = context->manifest.total_document_length;
        for (size_t event_index = 0;
             event_index < build.event_count;
             event_index++)
        {
            const ii42_page_query_l0_build_event *event =
                &build.events[event_index];
            ii42_page_query_l0_build_document *document =
                ii42_page_query_find_build_document(
                    documents,
                    document_count,
                    (uint32) event->document_slot
                );

            if (document == NULL)
            {
                ereport(ERROR, (errmsg("invalid ii42 query L0 document")));
            }
            if (!document->l0_placeholder &&
                event->sequence <= document->immutable_last_sequence)
            {
                continue;
            }
            document->visible_event = true;
            if (event->kind == II42_L0_RECORD_UPSERT)
            {
                if (document->live || visible_document_count == UINT64_MAX ||
                    total_document_length >
                        UINT64_MAX - event->document_length)
                {
                    ereport(ERROR, (errmsg("invalid ii42 query L0 upsert")));
                }
                document->live = true;
                document->shadows_immutable = true;
                document->document_length = event->document_length;
                document->born_sequence = event->sequence;
                document->heap_block = event->heap_block;
                document->heap_offset = event->heap_offset;
                visible_document_count++;
                total_document_length += event->document_length;
            }
            else if (event->kind == II42_L0_RECORD_RETIRE)
            {
                if (!document->live ||
                    document->document_length != event->document_length ||
                    visible_document_count == 0 ||
                    total_document_length < event->document_length)
                {
                    ereport(
                        ERROR,
                        (
                            errmsg(
                                "invalid ii42 query L0 retirement target"
                            ),
                            errdetail(
                                "slot=%u event_sequence=" UINT64_FORMAT
                                " event_length=%u live=%s "
                                "document_length=%u born_sequence="
                                UINT64_FORMAT " retirement_sequence="
                                UINT64_FORMAT " immutable_sequence="
                                UINT64_FORMAT " last_event_kind=%u "
                                "last_event_sequence=" UINT64_FORMAT " "
                                "document_tid=%u/%u placeholder=%s "
                                "manifest=%" PRIu64 " manifest_sequence="
                                UINT64_FORMAT " pending_segment=%" PRIu64
                                " pending_records=%u active_segment=%"
                                PRIu64 " active_records=%u.",
                                document->document_slot,
                                event->sequence,
                                event->document_length,
                                document->live ? "true" : "false",
                                document->document_length,
                                document->born_sequence,
                                document->initial_retirement_sequence,
                                document->immutable_last_sequence,
                                (unsigned int) document->last_applied_kind,
                                document->last_applied_sequence,
                                document->heap_block,
                                (unsigned int) document->heap_offset,
                                document->l0_placeholder
                                    ? "true"
                                    : "false",
                                context->manifest.manifest_id,
                                context->manifest.max_sequence,
                                context->root.pending_l0.segment_id,
                                context->root.pending_l0.record_count,
                                context->root.active_l0.segment_id,
                                context->root.active_l0.record_count
                            )
                        )
                    );
                }
                document->live = false;
                document->shadows_immutable = true;
                visible_document_count--;
                total_document_length -= event->document_length;
            }
            document->last_applied_kind = event->kind;
            document->last_applied_sequence = event->sequence;
        }
        if (visible_document_count > context->root.next_document_slot)
        {
            ereport(ERROR, (errmsg("invalid ii42 query L0 corpus state")));
        }

        if (build.contribution_count > 1)
        {
            qsort(
                build.contributions,
                build.contribution_count,
                sizeof(*build.contributions),
                ii42_page_query_cmp_l0_contribution
            );
        }
        projection.visible_document_count = visible_document_count;
        projection.total_document_length = total_document_length;
        projection.term_count = input->query_len;
        projection.visited_record_count = build.expected_record_count;
        projection.visible_record_count = (uint32) build.event_count;
        projection.snapshot_sensitive = build.snapshot_sensitive;
        if (projection.term_count > 0)
        {
            projection.terms = MemoryContextAllocZero(
                output_context,
                sizeof(*projection.terms) * projection.term_count
            );
        }
        for (size_t document_index = 0;
             document_index < document_count;
             document_index++)
        {
            if (documents[document_index].visible_event)
            {
                projection.document_count++;
            }
        }
        if (projection.document_count > 0)
        {
            projection.documents = MemoryContextAllocZero(
                output_context,
                sizeof(*projection.documents) * projection.document_count
            );
        }
        {
            size_t output_document_index = 0;

            for (size_t document_index = 0;
                 document_index < document_count;
                 document_index++)
            {
                const ii42_page_query_l0_build_document *source =
                    &documents[document_index];
                ii42_page_query_l0_document *target;

                if (!source->visible_event)
                {
                    continue;
                }
                target = &projection.documents[output_document_index++];
                target->document_slot = source->document_slot;
                target->document_length = source->document_length;
                target->born_sequence = source->born_sequence;
                target->heap_block = source->heap_block;
                target->heap_offset = source->heap_offset;
                target->live = source->live;
                target->shadows_immutable = source->shadows_immutable;
            }
        }

        for (size_t contribution_index = 0;
             contribution_index < build.contribution_count;
             contribution_index++)
        {
            const ii42_page_query_l0_build_contribution *source =
                &build.contributions[contribution_index];
            ii42_page_query_l0_build_document *document =
                ii42_page_query_find_build_document(
                    documents,
                    document_count,
                    source->document_slot
                );

            if (document != NULL && document->live &&
                document->visible_event)
            {
                projection.contribution_count++;
            }
        }
        if (projection.contribution_count > 0)
        {
            projection.contributions = MemoryContextAllocZero(
                output_context,
                sizeof(*projection.contributions) *
                    projection.contribution_count
            );
        }
        {
            size_t output_index = 0;
            uint32 previous_lexical_document = UINT32_MAX;
            uint32 previous_lexical_query = UINT32_MAX;

            for (size_t contribution_index = 0;
                 contribution_index < build.contribution_count;
                 contribution_index++)
            {
                const ii42_page_query_l0_build_contribution *source =
                    &build.contributions[contribution_index];
                ii42_page_query_l0_build_document *build_document =
                    ii42_page_query_find_build_document(
                        documents,
                        document_count,
                        source->document_slot
                    );
                const ii42_page_query_l0_document *public_document;
                size_t public_document_index;

                if (build_document == NULL || !build_document->live ||
                    !build_document->visible_event)
                {
                    continue;
                }
                public_document = ii42_page_query_l0_find_document(
                    &projection,
                    source->document_slot
                );
                if (public_document == NULL ||
                    source->contribution.query_index >= projection.term_count)
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid ii42 query L0 contribution"))
                    );
                }
                public_document_index = (size_t) (
                    public_document - projection.documents
                );
                if (projection.documents[public_document_index].
                        contribution_count == 0)
                {
                    projection.documents[public_document_index].
                        first_contribution = output_index;
                }
                projection.contributions[output_index++] =
                    source->contribution;
                projection.documents[public_document_index].
                    contribution_count++;

                if (source->contribution.kind ==
                    II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
                {
                    ii42_page_query_l0_term_stats *term =
                        &projection.terms[
                            source->contribution.query_index
                        ];

                    term->lexical_seen = true;
                    if (previous_lexical_document == source->document_slot &&
                        previous_lexical_query ==
                            source->contribution.query_index)
                    {
                        ereport(
                            ERROR,
                            (errmsg("duplicate ii42 query L0 lexical atom"))
                        );
                    }
                    if (term->lexical_document_frequency == UINT32_MAX)
                    {
                        ereport(
                            ERROR,
                            (errmsg("ii42 query L0 frequency overflow"))
                        );
                    }
                    term->lexical_document_frequency++;
                    previous_lexical_document = source->document_slot;
                    previous_lexical_query =
                        source->contribution.query_index;
                }
                else if (source->contribution.kind ==
                         II42_POSTING_EXTENT_SEMANTIC_IMPACT)
                {
                    projection.terms[source->contribution.query_index].
                        semantic_seen = true;
                }
                else
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid ii42 query L0 posting kind"))
                    );
                }
            }
            if (output_index != projection.contribution_count)
            {
                ereport(
                    ERROR,
                    (errmsg("invalid ii42 query L0 contribution closure"))
                );
            }
        }

        MemoryContextSwitchTo(old_context);
        MemoryContextDelete(temporary_context);
        temporary_context = NULL;
        ii42_page_query_l0_projection_free(projection_out);
        *projection_out = projection;
        ii42_page_query_l0_projection_init(&projection);
    }
    PG_CATCH();
    {
        MemoryContextSwitchTo(old_context);
        if (temporary_context != NULL)
        {
            MemoryContextDelete(temporary_context);
        }
        ii42_page_query_l0_projection_free(&projection);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

static ii42_status
ii42_page_query_cursor_load_block(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_term *term,
    ii42_page_query_cursor *cursor,
    ii42_page_query_stats *stats
)
{
    const ii42_segment_query_run *run;

    if (index_relation == NULL || context == NULL || term == NULL ||
        cursor == NULL || stats == NULL ||
        cursor->run_index >= term->plan.run_count)
    {
        return II42_ERR_INVALID;
    }
    run = &term->plan.runs[cursor->run_index];
    if (cursor->block_index >= run->block_count)
    {
        cursor->exhausted = true;
        return II42_OK;
    }
    ii42_segment_pages_load_query_term_block(
        index_relation,
        context,
        &term->plan,
        cursor->run_index,
        cursor->block_index,
        &cursor->block
    );
    stats->posting_block_reads++;
    if (cursor->block.view.len == 0 ||
        cursor->block.view.len >
            II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS ||
        (cursor->have_previous_document &&
         cursor->block.document_slots[0] <=
            cursor->previous_document_slot))
    {
        return II42_ERR_FORMAT;
    }
    cursor->posting_index = 0;
    cursor->exhausted = false;
    return II42_OK;
}

static ii42_status
ii42_page_query_cursor_advance(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_term *term,
    ii42_page_query_cursor *cursor,
    ii42_page_query_stats *stats
)
{
    if (cursor == NULL || cursor->exhausted ||
        cursor->posting_index >= cursor->block.view.len)
    {
        return II42_ERR_INVALID;
    }
    cursor->previous_document_slot =
        cursor->block.document_slots[cursor->posting_index];
    cursor->have_previous_document = true;
    cursor->posting_index++;
    if (cursor->posting_index < cursor->block.view.len)
    {
        if (cursor->block.document_slots[cursor->posting_index] <=
            cursor->previous_document_slot)
        {
            return II42_ERR_FORMAT;
        }
        return II42_OK;
    }
    cursor->block_index++;
    return ii42_page_query_cursor_load_block(
        index_relation,
        context,
        term,
        cursor,
        stats
    );
}

static bool
ii42_page_query_run_needs_live_frequency(
    const ii42_segment_query_context *context,
    const ii42_segment_query_run *run
)
{
    return run->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL ||
        (run->kind == II42_POSTING_EXTENT_LEXICAL_IMPACT &&
         ii42_method_requires_nonoccurrence(
             context->query_contract.params.method));
}

static ii42_status
ii42_page_query_reset_cursors(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    size_t cursor_capacity,
    bool frequency_only,
    size_t *cursor_count_out,
    ii42_page_query_stats *stats
)
{
    size_t cursor_index = 0;

    if (cursor_count_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *cursor_count_out = 0;
    memset(
        cleanup->cursors,
        0,
        cursor_capacity * sizeof(*cleanup->cursors)
    );
    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        ii42_page_query_term *term = &cleanup->terms[term_index];

        term->first_cursor = (uint32) cursor_index;
        term->cursor_count = 0;
        for (uint32 run_index = 0;
             run_index < term->plan.run_count;
             run_index++)
        {
            ii42_page_query_cursor *cursor;
            ii42_status status;

            if (frequency_only &&
                !ii42_page_query_run_needs_live_frequency(
                    context,
                    &term->plan.runs[run_index]))
            {
                continue;
            }
            if (cursor_index >= cursor_capacity)
            {
                return II42_ERR_RANGE;
            }
            cursor = &cleanup->cursors[cursor_index++];
            term->cursor_count++;
            cursor->term_index = (uint32) term_index;
            cursor->run_index = run_index;
            status = ii42_page_query_cursor_load_block(
                index_relation,
                context,
                term,
                cursor,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
    }
    *cursor_count_out = cursor_index;
    return !frequency_only && cursor_index != cursor_capacity
        ? II42_ERR_FORMAT
        : II42_OK;
}

static bool
ii42_page_query_next_document(
    const ii42_page_query_cursor *cursors,
    size_t cursor_count,
    uint32 *document_slot_out
)
{
    uint32 document_slot = UINT32_MAX;
    bool found = false;

    for (size_t cursor_index = 0;
         cursor_index < cursor_count;
         cursor_index++)
    {
        const ii42_page_query_cursor *cursor =
            &cursors[cursor_index];
        uint32 candidate;

        if (cursor->exhausted)
        {
            continue;
        }
        candidate = cursor->block.document_slots[
            cursor->posting_index
        ];
        if (!found || candidate < document_slot)
        {
            document_slot = candidate;
            found = true;
        }
    }
    if (found)
    {
        *document_slot_out = document_slot;
    }
    return found;
}

static ii42_status
ii42_page_query_load_document(
    Relation index_relation,
    const ii42_segment_query_context *context,
    uint32 document_slot,
    ii42_page_query_cleanup *cleanup,
    bool *document_block_loaded,
    const ii42_document_cow_record **record_out,
    ii42_page_query_stats *stats
)
{
    uint32 block_id = document_slot >>
        context->query_contract.block_shift;
    uint32 local_slot;

    if (!*document_block_loaded ||
        cleanup->document_block.block_id != block_id)
    {
        if (*document_block_loaded &&
            cleanup->document_block.block_id > block_id)
        {
            return II42_ERR_FORMAT;
        }
        ii42_segment_pages_load_query_document_block(
            index_relation,
            context,
            block_id,
            &cleanup->document_block
        );
        *document_block_loaded = true;
        stats->document_block_reads++;
        if (cleanup->document_block.record_count >
            stats->max_document_block_records)
        {
            stats->max_document_block_records =
                cleanup->document_block.record_count;
        }
    }
    if (document_slot <
        cleanup->document_block.first_document_slot)
    {
        return II42_ERR_FORMAT;
    }
    local_slot = document_slot -
        cleanup->document_block.first_document_slot;
    if (local_slot >= cleanup->document_block.record_count ||
        cleanup->document_block.records[
            local_slot
        ].version.document_slot != document_slot)
    {
        return II42_ERR_FORMAT;
    }
    *record_out = &cleanup->document_block.records[local_slot];
    return II42_OK;
}

static ii42_status
ii42_page_query_count_live_frequencies(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    size_t cursor_count,
    ii42_page_query_stats *stats
)
{
    bool document_block_loaded = false;
    uint32 document_slot;
    size_t frequency_cursor_count = 0;
    ii42_status status;

    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        cleanup->terms[term_index].immutable_live_document_frequency = 0;
        cleanup->terms[term_index].live_document_frequency = 0;
    }
    status = ii42_page_query_reset_cursors(
        index_relation,
        context,
        cleanup,
        term_count,
        cursor_count,
        true,
        &frequency_cursor_count,
        stats
    );
    if (status != II42_OK)
    {
        return status;
    }
    while (ii42_page_query_next_document(
        cleanup->cursors,
        frequency_cursor_count,
        &document_slot))
    {
        const ii42_document_cow_record *record;
        bool live;

        status = ii42_page_query_load_document(
            index_relation,
            context,
            document_slot,
            cleanup,
            &document_block_loaded,
            &record,
            stats
        );
        if (status != II42_OK)
        {
            return status;
        }
        live = ii42_page_query_document_is_live(record);
        if (live && projection != NULL)
        {
            const ii42_page_query_l0_document *projected_document =
                ii42_page_query_l0_find_document(
                    projection,
                    document_slot
                );

            if (projected_document != NULL &&
                projected_document->shadows_immutable)
            {
                live = false;
            }
        }
        stats->documents_examined++;
        for (size_t cursor_index = 0;
             cursor_index < frequency_cursor_count;
             cursor_index++)
        {
            ii42_page_query_cursor *cursor =
                &cleanup->cursors[cursor_index];
            ii42_page_query_term *term;
            const ii42_segment_query_run *run;

            if (cursor->exhausted ||
                cursor->block.document_slots[
                    cursor->posting_index
                ] != document_slot)
            {
                continue;
            }
            term = &cleanup->terms[cursor->term_index];
            run = &term->plan.runs[cursor->run_index];
            stats->postings_examined++;
            if (live &&
                (run->kind ==
                    II42_POSTING_EXTENT_LEXICAL_NEUTRAL ||
                 run->kind ==
                    II42_POSTING_EXTENT_LEXICAL_IMPACT))
            {
                if (term->live_document_frequency == UINT32_MAX)
                {
                    return II42_ERR_RANGE;
                }
                term->immutable_live_document_frequency++;
                term->live_document_frequency++;
            }
            status = ii42_page_query_cursor_advance(
                index_relation,
                context,
                term,
                cursor,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
    }
    if (projection != NULL)
    {
        for (size_t term_index = 0;
             term_index < term_count;
             term_index++)
        {
            ii42_page_query_term *term = &cleanup->terms[term_index];
            uint32 added = term->query_index == UINT32_MAX
                ? 0
                : projection->terms[term->query_index].
                    lexical_document_frequency;

            if (term->live_document_frequency > UINT32_MAX - added)
            {
                return II42_ERR_RANGE;
            }
            term->live_document_frequency += added;
        }
    }
    return II42_OK;
}

static ii42_status
ii42_page_query_prepare_term_statistics(
    const ii42_segment_query_context *context,
    uint64 visible_document_count,
    double average_document_length,
    ii42_page_query_cleanup *cleanup,
    size_t term_count
)
{
    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        ii42_page_query_term *term = &cleanup->terms[term_index];

        if (term->immutable_live_document_frequency >
            term->plan.raw_document_frequency ||
        term->live_document_frequency >
            visible_document_count)
        {
            return II42_ERR_FORMAT;
        }
        if (!term->lexical_neutral_seen &&
            !(term->lexical_impact_seen &&
              ii42_method_requires_nonoccurrence(
                  context->query_contract.params.method)))
        {
            continue;
        }
        if (term->live_document_frequency == 0)
        {
            if (term->lexical_impact_seen)
            {
                return II42_ERR_FORMAT;
            }
            continue;
        }
        term->idf = ii42_score_idf(
            context->query_contract.params.idf_method,
            (double) term->live_document_frequency,
            (double) visible_document_count
        );
        if (ii42_method_requires_nonoccurrence(
                context->query_contract.params.method))
        {
            term->nonoccurrence = (float) (
                term->idf * ii42_score_tfc(
                    context->query_contract.params.method,
                    0.0,
                    average_document_length,
                    average_document_length,
                    context->query_contract.params.k1,
                    context->query_contract.params.b,
                    context->query_contract.params.delta
                )
            );
            if (!isfinite(term->nonoccurrence))
            {
                return II42_ERR_RANGE;
            }
        }
    }
    return II42_OK;
}

static ii42_status
ii42_page_query_score_l0_document(
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    const ii42_page_query_l0_document *document,
    ii42_page_query_cleanup *cleanup,
    double average_document_length,
    float *score_out
)
{
    float score = 0.0f;

    if (context == NULL || projection == NULL || document == NULL ||
        cleanup == NULL || score_out == NULL || !document->live ||
        document->first_contribution > projection->contribution_count ||
        document->contribution_count >
            projection->contribution_count - document->first_contribution)
    {
        return II42_ERR_INVALID;
    }
    for (size_t local_index = 0;
         local_index < document->contribution_count;
         local_index++)
    {
        const ii42_page_query_l0_contribution *contribution =
            &projection->contributions[
                document->first_contribution + local_index
            ];
        uint32 term_index;
        ii42_page_query_term *term;

        if (contribution->query_index >= projection->term_count)
        {
            return II42_ERR_FORMAT;
        }
        term_index = cleanup->query_term_map[contribution->query_index];
        if (term_index == UINT32_MAX)
        {
            return II42_ERR_FORMAT;
        }
        term = &cleanup->terms[term_index];
        if (contribution->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
        {
            double tfc;

            if (term->live_document_frequency == 0)
            {
                return II42_ERR_FORMAT;
            }
            tfc = ii42_score_tfc(
                context->query_contract.params.method,
                (double) contribution->value.term_frequency,
                (double) document->document_length,
                average_document_length,
                context->query_contract.params.k1,
                context->query_contract.params.b,
                context->query_contract.params.delta
            );
            score += (float) (
                (double) term->query_weight *
                (term->idf * tfc - (double) term->nonoccurrence)
            );
        }
        else if (contribution->kind ==
                 II42_POSTING_EXTENT_SEMANTIC_IMPACT)
        {
            score += term->query_weight * contribution->value.impact;
        }
        else
        {
            return II42_ERR_FORMAT;
        }
    }
    *score_out = score;
    return II42_OK;
}

static ii42_status
ii42_page_query_block_cursor_load(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_term *term,
    ii42_page_query_block_cursor *cursor,
    ii42_page_query_stats *stats
)
{
    const ii42_segment_query_run *run;

    if (index_relation == NULL || context == NULL || term == NULL ||
        cursor == NULL || stats == NULL ||
        cursor->run_index >= term->plan.run_count)
    {
        return II42_ERR_INVALID;
    }
    run = &term->plan.runs[cursor->run_index];
    if (cursor->block_index >= run->block_count)
    {
        cursor->exhausted = true;
        return II42_OK;
    }
    ii42_segment_pages_load_query_term_block_record(
        index_relation,
        context,
        &term->plan,
        cursor->run_index,
        cursor->block_index,
        &cursor->record
    );
    stats->posting_block_metadata_reads++;
    if (cursor->have_previous_block &&
        cursor->record.block_id <= cursor->previous_block_id)
    {
        return II42_ERR_FORMAT;
    }
    cursor->exhausted = false;
    return II42_OK;
}

static ii42_status
ii42_page_query_reset_block_cursors(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    size_t cursor_count,
    ii42_page_query_stats *stats
)
{
    size_t cursor_index = 0;

    if (cursor_count == 0)
    {
        return II42_OK;
    }
    free(cleanup->block_cursors);
    cleanup->block_cursors = NULL;
    cleanup->block_cursors = calloc(
        cursor_count,
        sizeof(*cleanup->block_cursors)
    );
    if (cleanup->block_cursors == NULL)
    {
        return II42_ERR_NOMEM;
    }
    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        const ii42_page_query_term *term = &cleanup->terms[term_index];

        for (uint32 run_index = 0;
             run_index < term->plan.run_count;
             run_index++)
        {
            ii42_page_query_block_cursor *cursor;
            ii42_status status;

            if (cursor_index >= cursor_count)
            {
                return II42_ERR_FORMAT;
            }
            cursor = &cleanup->block_cursors[cursor_index++];
            cursor->term_index = (uint32) term_index;
            cursor->run_index = run_index;
            status = ii42_page_query_block_cursor_load(
                index_relation,
                context,
                term,
                cursor,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
    }
    return cursor_index == cursor_count
        ? II42_OK
        : II42_ERR_FORMAT;
}

static ii42_status
ii42_page_query_prepare_warmup_blocks(
    ii42_page_query_cleanup *cleanup,
    size_t cursor_count
)
{
    size_t block_capacity;
    size_t snapshot_count;

    if (cleanup == NULL || cursor_count == 0 ||
        cleanup->accumulator.capacity == 0)
    {
        return II42_ERR_INVALID;
    }
    block_capacity =
        (cleanup->accumulator.capacity +
         II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS - 1) /
        II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS;
    block_capacity = Max(block_capacity * 2, (size_t) 4);
    block_capacity = Min(block_capacity, (size_t) 32);
    if (block_capacity > SIZE_MAX / cursor_count)
    {
        return II42_ERR_RANGE;
    }
    snapshot_count = block_capacity * cursor_count;
    cleanup->warmup_blocks = calloc(
        block_capacity,
        sizeof(*cleanup->warmup_blocks)
    );
    cleanup->warmup_cursor_snapshots = calloc(
        snapshot_count,
        sizeof(*cleanup->warmup_cursor_snapshots)
    );
    if (cleanup->warmup_blocks == NULL ||
        cleanup->warmup_cursor_snapshots == NULL)
    {
        return II42_ERR_NOMEM;
    }
    cleanup->warmup_block_capacity = block_capacity;
    return II42_OK;
}

static bool
ii42_page_query_warmup_block_is_better(
    float upper_bound,
    uint32 block_id,
    const ii42_page_query_warmup_block *candidate
)
{
    return upper_bound > candidate->upper_bound ||
        (upper_bound == candidate->upper_bound &&
         block_id < candidate->block_id);
}

static void
ii42_page_query_consider_warmup_block(
    ii42_page_query_cleanup *cleanup,
    size_t cursor_count,
    uint32 block_id,
    float upper_bound
)
{
    size_t slot;
    ii42_page_query_warmup_block *candidate;

    if (cleanup->warmup_block_count <
        cleanup->warmup_block_capacity)
    {
        slot = cleanup->warmup_block_count++;
    }
    else
    {
        slot = 0;
        for (size_t candidate_index = 1;
             candidate_index < cleanup->warmup_block_count;
             candidate_index++)
        {
            if (ii42_page_query_warmup_block_is_better(
                    cleanup->warmup_blocks[slot].upper_bound,
                    cleanup->warmup_blocks[slot].block_id,
                    &cleanup->warmup_blocks[candidate_index]))
            {
                slot = candidate_index;
            }
        }
        if (!ii42_page_query_warmup_block_is_better(
                upper_bound,
                block_id,
                &cleanup->warmup_blocks[slot]))
        {
            return;
        }
    }
    candidate = &cleanup->warmup_blocks[slot];
    candidate->snapshot_offset = slot * cursor_count;
    candidate->block_id = block_id;
    candidate->upper_bound = upper_bound;
    candidate->scored = false;
    memcpy(
        &cleanup->warmup_cursor_snapshots[
            candidate->snapshot_offset
        ],
        cleanup->block_cursors,
        cursor_count * sizeof(*cleanup->block_cursors)
    );
}

static bool
ii42_page_query_is_warmup_block(
    const ii42_page_query_cleanup *cleanup,
    uint32 block_id
)
{
    for (size_t block_index = 0;
         block_index < cleanup->warmup_block_count;
         block_index++)
    {
        if (cleanup->warmup_blocks[block_index].block_id == block_id)
        {
            return true;
        }
    }
    return false;
}

static bool
ii42_page_query_next_block(
    const ii42_page_query_block_cursor *cursors,
    size_t cursor_count,
    uint32 *block_id_out
)
{
    uint32 block_id = UINT32_MAX;
    bool found = false;

    for (size_t cursor_index = 0;
         cursor_index < cursor_count;
         cursor_index++)
    {
        const ii42_page_query_block_cursor *cursor =
            &cursors[cursor_index];

        if (!cursor->exhausted &&
            (!found || cursor->record.block_id < block_id))
        {
            block_id = cursor->record.block_id;
            found = true;
        }
    }
    if (found)
    {
        *block_id_out = block_id;
    }
    return found;
}

static ii42_status
ii42_page_query_block_upper_bound(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t cursor_count,
    uint32 block_id,
    uint64 visible_document_count,
    uint64 total_document_length,
    float *upper_bound_out
)
{
    ii42_document_cow_length_extrema document_extrema = {0};
    ii42_index index_shape;
    ii42_corpus_stats corpus_stats;
    double total_upper_bound = 0.0;
    bool document_extrema_loaded = false;

    if (upper_bound_out == NULL || visible_document_count == 0 ||
        total_document_length == 0 ||
        context->manifest.document_slot_count > UINT32_MAX)
    {
        return II42_ERR_INVALID;
    }
    memset(&index_shape, 0, sizeof(index_shape));
    index_shape.num_docs =
        (uint32) context->manifest.document_slot_count;
    index_shape.params = context->query_contract.params;
    memset(&corpus_stats, 0, sizeof(corpus_stats));
    corpus_stats.document_count = visible_document_count;
    corpus_stats.total_document_length = total_document_length;

    for (size_t cursor_index = 0;
         cursor_index < cursor_count;
         cursor_index++)
    {
        const ii42_page_query_block_cursor *cursor =
            &cleanup->block_cursors[cursor_index];
        const ii42_page_query_term *term;
        ii42_posting_block_bound bound;
        float contribution_bound;
        ii42_status status;

        if (cursor->exhausted || cursor->record.block_id != block_id)
        {
            continue;
        }
        term = &cleanup->terms[cursor->term_index];
        if (cursor->record.kind ==
                II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
            !document_extrema_loaded)
        {
            ii42_segment_pages_load_document_block_extrema(
                index_relation,
                &context->root,
                &context->manifest,
                &context->query_contract,
                block_id,
                &document_extrema
            );
            document_extrema_loaded = true;
        }
        memset(&bound, 0, sizeof(bound));
        bound.posting_offset = cursor->record.posting_offset;
        bound.posting_count = cursor->record.posting_count;
        bound.block_id = cursor->record.block_id;
        bound.first_document_id = cursor->record.first_document_id;
        bound.last_document_id = cursor->record.last_document_id;
        bound.min_term_frequency = cursor->record.min_term_frequency;
        bound.max_term_frequency = cursor->record.max_term_frequency;
        bound.min_impact = cursor->record.min_impact;
        bound.max_impact = cursor->record.max_impact;
        bound.kind = cursor->record.kind;
        if (document_extrema_loaded)
        {
            bound.min_document_length =
                document_extrema.min_document_length;
            bound.max_document_length =
                document_extrema.max_document_length;
        }
        /*
         * A term run may still contain retired postings until reclamation.
         * Frequency counting has already proved that such a lexical run has
         * no visible contribution, so its safe upper bound is zero.
         */
        if (bound.kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
            term->live_document_frequency == 0)
        {
            continue;
        }
        status = ii42_posting_block_score_upper_bound(
            &index_shape,
            &corpus_stats,
            term->live_document_frequency,
            &bound,
            term->query_weight,
            &contribution_bound
        );
        if (status != II42_OK)
        {
            return status;
        }
        total_upper_bound = nextafter(
            total_upper_bound + (double) contribution_bound,
            INFINITY
        );
    }
    if (!isfinite(total_upper_bound) || total_upper_bound > FLT_MAX)
    {
        *upper_bound_out = INFINITY;
    }
    else
    {
        *upper_bound_out = nextafterf(
            (float) total_upper_bound,
            INFINITY
        );
    }
    return II42_OK;
}

static bool
ii42_page_query_block_record_matches(
    const ii42_posting_block_record *left,
    const ii42_segment_query_block *right
)
{
    return left->posting_offset == right->source_posting_offset &&
        left->posting_count == right->record.posting_count &&
        left->block_id == right->record.block_id &&
        left->first_document_id == right->record.first_document_id &&
        left->last_document_id == right->record.last_document_id &&
        left->min_term_frequency == right->record.min_term_frequency &&
        left->max_term_frequency == right->record.max_term_frequency &&
        left->min_impact == right->record.min_impact &&
        left->max_impact == right->record.max_impact &&
        left->kind == right->record.kind;
}

static ii42_status
ii42_page_query_score_block(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t cursor_count,
    uint32 block_id,
    double average_document_length,
    ii42_page_query_stats *stats
)
{
    float scores[II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS] = {0};
    bool touched[II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS] = {0};

    ii42_segment_pages_load_query_document_block(
        index_relation,
        context,
        block_id,
        &cleanup->document_block
    );
    stats->document_block_reads++;
    if (cleanup->document_block.record_count >
        stats->max_document_block_records)
    {
        stats->max_document_block_records =
            cleanup->document_block.record_count;
    }

    for (size_t cursor_index = 0;
         cursor_index < cursor_count;
         cursor_index++)
    {
        ii42_page_query_block_cursor *cursor =
            &cleanup->block_cursors[cursor_index];
        ii42_page_query_term *term;
        const ii42_segment_query_run *run;
        ii42_segment_query_block block;

        if (cursor->exhausted || cursor->record.block_id != block_id)
        {
            continue;
        }
        term = &cleanup->terms[cursor->term_index];
        run = &term->plan.runs[cursor->run_index];
        ii42_segment_pages_load_query_term_block(
            index_relation,
            context,
            &term->plan,
            cursor->run_index,
            cursor->block_index,
            &block
        );
        stats->posting_block_reads++;
        if (!ii42_page_query_block_record_matches(
                &cursor->record,
                &block))
        {
            return II42_ERR_FORMAT;
        }
        for (uint32 posting_index = 0;
             posting_index < block.view.len;
             posting_index++)
        {
            uint32 document_slot = block.document_slots[posting_index];
            uint32 local_slot;
            const ii42_document_cow_record *record;

            if (document_slot <
                    cleanup->document_block.first_document_slot)
            {
                return II42_ERR_FORMAT;
            }
            local_slot = document_slot -
                cleanup->document_block.first_document_slot;
            if (local_slot >= cleanup->document_block.record_count)
            {
                return II42_ERR_FORMAT;
            }
            record = &cleanup->document_block.records[local_slot];
            if (record->version.document_slot != document_slot)
            {
                return II42_ERR_FORMAT;
            }
            stats->postings_examined++;
            touched[local_slot] = true;
            if (!ii42_page_query_document_is_live(record))
            {
                continue;
            }
            if (run->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
            {
                double tfc;

                if (term->live_document_frequency == 0)
                {
                    return II42_ERR_FORMAT;
                }
                tfc = ii42_score_tfc(
                    context->query_contract.params.method,
                    (double) block.values[
                        posting_index
                    ].term_frequency,
                    (double) record->version.document_length,
                    average_document_length,
                    context->query_contract.params.k1,
                    context->query_contract.params.b,
                    context->query_contract.params.delta
                );
                scores[local_slot] += (float) (
                    (double) term->query_weight *
                    (term->idf * tfc - (double) term->nonoccurrence)
                );
            }
            else if (run->kind ==
                         II42_POSTING_EXTENT_SEMANTIC_IMPACT ||
                     run->kind ==
                         II42_POSTING_EXTENT_LEXICAL_IMPACT)
            {
                scores[local_slot] += term->query_weight *
                    block.values[posting_index].impact;
            }
            else
            {
                return II42_ERR_FORMAT;
            }
        }
    }
    for (uint32 local_slot = 0;
         local_slot < cleanup->document_block.record_count;
         local_slot++)
    {
        const ii42_document_cow_record *record =
            &cleanup->document_block.records[local_slot];
        ii42_status status;

        if (!touched[local_slot])
        {
            continue;
        }
        stats->documents_examined++;
        if (!ii42_page_query_document_is_live(record) ||
            scores[local_slot] <= 0.0f)
        {
            continue;
        }
        stats->positive_document_count++;
        status = ii42_topk_accumulator_offer(
            &cleanup->accumulator,
            scores[local_slot],
            (uint32) record->version.document_slot,
            record->version.born_sequence
        );
        if (status != II42_OK)
        {
            return status;
        }
    }
    return II42_OK;
}

static ii42_status
ii42_page_query_advance_block(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t cursor_count,
    uint32 block_id,
    ii42_page_query_stats *stats
)
{
    for (size_t cursor_index = 0;
         cursor_index < cursor_count;
         cursor_index++)
    {
        ii42_page_query_block_cursor *cursor =
            &cleanup->block_cursors[cursor_index];
        ii42_page_query_term *term;
        ii42_status status;

        if (cursor->exhausted || cursor->record.block_id != block_id)
        {
            continue;
        }
        if (cursor->block_index == UINT32_MAX)
        {
            return II42_ERR_RANGE;
        }
        cursor->previous_block_id = block_id;
        cursor->have_previous_block = true;
        cursor->block_index++;
        term = &cleanup->terms[cursor->term_index];
        status = ii42_page_query_block_cursor_load(
            index_relation,
            context,
            term,
            cursor,
            stats
        );
        if (status != II42_OK)
        {
            return status;
        }
    }
    return II42_OK;
}

static ii42_status
ii42_page_query_score_positive_blocks(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    size_t cursor_count,
    uint64 visible_document_count,
    uint64 total_document_length,
    double average_document_length,
    ii42_page_query_stats *stats
)
{
    uint32 block_id;
    bool warmup_enabled = cursor_count <= 8;
    ii42_status status;

    status = ii42_page_query_reset_block_cursors(
        index_relation,
        context,
        cleanup,
        term_count,
        cursor_count,
        stats
    );
    if (status != II42_OK)
    {
        return status;
    }
    if (warmup_enabled)
    {
        status = ii42_page_query_prepare_warmup_blocks(
            cleanup,
            cursor_count
        );
        if (status != II42_OK)
        {
            return status;
        }
        while (ii42_page_query_next_block(
            cleanup->block_cursors,
            cursor_count,
            &block_id))
        {
            float upper_bound;

            stats->blocks_considered++;
            status = ii42_page_query_block_upper_bound(
                index_relation,
                context,
                cleanup,
                cursor_count,
                block_id,
                visible_document_count,
                total_document_length,
                &upper_bound
            );
            if (status != II42_OK)
            {
                return status;
            }
            ii42_page_query_consider_warmup_block(
                cleanup,
                cursor_count,
                block_id,
                upper_bound
            );
            status = ii42_page_query_advance_block(
                index_relation,
                context,
                cleanup,
                cursor_count,
                block_id,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
        for (size_t scored_count = 0;
             scored_count < cleanup->warmup_block_count;
             scored_count++)
        {
            size_t best_index = SIZE_MAX;

            for (size_t candidate_index = 0;
                 candidate_index < cleanup->warmup_block_count;
                 candidate_index++)
            {
                const ii42_page_query_warmup_block *candidate =
                    &cleanup->warmup_blocks[candidate_index];

                if (candidate->scored)
                {
                    continue;
                }
                if (best_index == SIZE_MAX ||
                    ii42_page_query_warmup_block_is_better(
                        candidate->upper_bound,
                        candidate->block_id,
                        &cleanup->warmup_blocks[best_index]))
                {
                    best_index = candidate_index;
                }
            }
            if (best_index == SIZE_MAX)
            {
                return II42_ERR_FORMAT;
            }
            memcpy(
                cleanup->block_cursors,
                &cleanup->warmup_cursor_snapshots[
                    cleanup->warmup_blocks[best_index].snapshot_offset
                ],
                cursor_count * sizeof(*cleanup->block_cursors)
            );
            status = ii42_page_query_score_block(
                index_relation,
                context,
                cleanup,
                cursor_count,
                cleanup->warmup_blocks[best_index].block_id,
                average_document_length,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
            cleanup->warmup_blocks[best_index].scored = true;
            stats->blocks_scored++;
        }
        status = ii42_page_query_reset_block_cursors(
            index_relation,
            context,
            cleanup,
            term_count,
            cursor_count,
            stats
        );
        if (status != II42_OK)
        {
            return status;
        }
    }
    while (ii42_page_query_next_block(
        cleanup->block_cursors,
        cursor_count,
        &block_id))
    {
        float upper_bound;
        bool skip;

        if (warmup_enabled &&
            ii42_page_query_is_warmup_block(cleanup, block_id))
        {
            status = ii42_page_query_advance_block(
                index_relation,
                context,
                cleanup,
                cursor_count,
                block_id,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
            continue;
        }
        if (!warmup_enabled)
        {
            stats->blocks_considered++;
        }
        status = ii42_page_query_block_upper_bound(
            index_relation,
            context,
            cleanup,
            cursor_count,
            block_id,
            visible_document_count,
            total_document_length,
            &upper_bound
        );
        if (status != II42_OK)
        {
            return status;
        }
        skip = cleanup->accumulator.len ==
                cleanup->accumulator.capacity &&
            upper_bound < cleanup->accumulator.heap[0].score;
        if (skip)
        {
            stats->blocks_skipped++;
            for (size_t cursor_index = 0;
                 cursor_index < cursor_count;
                 cursor_index++)
            {
                const ii42_page_query_block_cursor *cursor =
                    &cleanup->block_cursors[cursor_index];

                if (!cursor->exhausted &&
                    cursor->record.block_id == block_id)
                {
                    stats->postings_skipped +=
                        cursor->record.posting_count;
                }
            }
        }
        else
        {
            status = ii42_page_query_score_block(
                index_relation,
                context,
                cleanup,
                cursor_count,
                block_id,
                average_document_length,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
            stats->blocks_scored++;
        }
        status = ii42_page_query_advance_block(
            index_relation,
            context,
            cleanup,
            cursor_count,
            block_id,
            stats
        );
        if (status != II42_OK)
        {
            return status;
        }
    }
    return stats->blocks_scored + stats->blocks_skipped ==
        stats->blocks_considered
        ? II42_OK
        : II42_ERR_FORMAT;
}

static bool
ii42_page_query_materialization_add(
    uint64 *total,
    uint64 count,
    uint64 item_size
)
{
    uint64 bytes;

    if (total == NULL ||
        (count != 0 && item_size > UINT64_MAX / count))
    {
        return false;
    }
    bytes = count * item_size;
    if (*total > UINT64_MAX - bytes)
    {
        return false;
    }
    *total += bytes;
    return *total <= II42_PAGE_QUERY_MATERIALIZATION_LIMIT;
}

static bool
ii42_page_query_materialization_budget(
    const ii42_segment_query_context *context,
    const ii42_page_query_cleanup *cleanup,
    size_t term_count,
    uint64 *bytes_out,
    size_t *block_count_out
)
{
    uint64 bytes = 0;
    uint64 block_count = 0;

    if (context == NULL || cleanup == NULL || bytes_out == NULL ||
        block_count_out == NULL || term_count <= 8 ||
        context->root.active_l0.record_count != 0 ||
        context->root.pending_l0.record_count != 0 ||
        context->manifest.visible_document_count !=
            context->manifest.document_slot_count ||
        !ii42_page_query_materialization_add(
            &bytes,
            term_count,
            sizeof(ii42_segment_query_term)))
    {
        return false;
    }
    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        const ii42_segment_query_term_plan *plan =
            &cleanup->terms[term_index].plan;
        uint64 extent_capacity = plan->run_count == 0 ? 0 : 4;

        while (extent_capacity < plan->run_count)
        {
            if (extent_capacity > UINT64_MAX / 2)
            {
                return false;
            }
            extent_capacity *= 2;
        }
        if (!ii42_page_query_materialization_add(
                &bytes,
                extent_capacity,
                sizeof(ii42_segment_query_extent)))
        {
            return false;
        }

        for (uint32 run_index = 0;
             run_index < plan->run_count;
             run_index++)
        {
            const ii42_segment_query_run *run =
                &plan->runs[run_index];

            if (!ii42_page_query_materialization_add(
                    &bytes,
                    run->posting_count,
                    sizeof(uint32) + sizeof(ii42_posting_value)) ||
                !ii42_page_query_materialization_add(
                    &bytes,
                    run->block_count,
                    sizeof(ii42_posting_block_record) +
                        sizeof(uint32)) ||
                block_count > SIZE_MAX - run->block_count)
            {
                return false;
            }
            block_count += run->block_count;
        }
    }
    if (block_count == 0 || block_count > SIZE_MAX)
    {
        return false;
    }
    *bytes_out = bytes;
    *block_count_out = (size_t) block_count;
    return true;
}

static int
ii42_page_query_compare_block_ids(const void *left, const void *right)
{
    uint32 a = *(const uint32 *) left;
    uint32 b = *(const uint32 *) right;

    return a < b ? -1 : a > b ? 1 : 0;
}

static const ii42_posting_block_record *
ii42_page_query_find_materialized_block(
    const ii42_posting_extent *extent,
    uint32 block_id
)
{
    uint32 low = 0;
    uint32 high;

    if (extent == NULL || extent->blocks == NULL)
    {
        return NULL;
    }
    high = extent->block_count;
    while (low < high)
    {
        uint32 middle = low + (high - low) / 2;
        uint32 candidate = extent->blocks[middle].block_id;

        if (candidate < block_id)
        {
            low = middle + 1;
        }
        else
        {
            high = middle;
        }
    }
    return low < extent->block_count &&
        extent->blocks[low].block_id == block_id
        ? &extent->blocks[low]
        : NULL;
}

static ii42_status
ii42_page_query_score_materialized_block(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    uint32 block_id,
    double average_document_length,
    ii42_page_query_stats *stats
)
{
    float scores[II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS] = {0};
    bool touched[II42_SEGMENT_QUERY_BLOCK_MAX_POSTINGS] = {0};

    ii42_segment_pages_load_query_document_block(
        index_relation,
        context,
        block_id,
        &cleanup->document_block
    );
    stats->document_block_reads++;
    stats->max_document_block_records = Max(
        stats->max_document_block_records,
        cleanup->document_block.record_count
    );

    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        const ii42_page_query_term *term = &cleanup->terms[term_index];
        const ii42_segment_query_term *materialized =
            &cleanup->materialized_terms[term_index];

        for (uint32 extent_index = 0;
             extent_index < materialized->extent_count;
             extent_index++)
        {
            const ii42_posting_extent *extent =
                &materialized->extents[extent_index].view;
            const ii42_posting_block_record *record =
                ii42_page_query_find_materialized_block(
                    extent,
                    block_id
                );

            if (record == NULL)
            {
                continue;
            }
            if (record->posting_offset > extent->len ||
                record->posting_count >
                    extent->len - record->posting_offset)
            {
                return II42_ERR_FORMAT;
            }
            for (uint32 local_posting = 0;
                 local_posting < record->posting_count;
                 local_posting++)
            {
                uint64 posting_index =
                    record->posting_offset + local_posting;
                uint32 document_slot = extent->indices[posting_index];
                uint32 local_slot;
                const ii42_document_cow_record *document;

                if (document_slot <
                        cleanup->document_block.first_document_slot)
                {
                    return II42_ERR_FORMAT;
                }
                local_slot = document_slot -
                    cleanup->document_block.first_document_slot;
                if (local_slot >= cleanup->document_block.record_count)
                {
                    return II42_ERR_FORMAT;
                }
                document = &cleanup->document_block.records[local_slot];
                if (document->version.document_slot != document_slot)
                {
                    return II42_ERR_FORMAT;
                }
                stats->postings_examined++;
                touched[local_slot] = true;
                if (!ii42_page_query_document_is_live(document))
                {
                    return II42_ERR_FORMAT;
                }
                if (extent->kind ==
                    II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
                {
                    double tfc;

                    if (term->live_document_frequency == 0)
                    {
                        return II42_ERR_FORMAT;
                    }
                    tfc = ii42_score_tfc(
                        context->query_contract.params.method,
                        (double) extent->values[
                            posting_index
                        ].term_frequency,
                        (double) document->version.document_length,
                        average_document_length,
                        context->query_contract.params.k1,
                        context->query_contract.params.b,
                        context->query_contract.params.delta
                    );
                    scores[local_slot] += (float) (
                        (double) term->query_weight *
                        (term->idf * tfc -
                         (double) term->nonoccurrence)
                    );
                }
                else if (extent->kind ==
                             II42_POSTING_EXTENT_SEMANTIC_IMPACT ||
                         extent->kind ==
                             II42_POSTING_EXTENT_LEXICAL_IMPACT)
                {
                    scores[local_slot] += term->query_weight *
                        extent->values[posting_index].impact;
                }
                else
                {
                    return II42_ERR_FORMAT;
                }
            }
        }
    }
    for (uint32 local_slot = 0;
         local_slot < cleanup->document_block.record_count;
         local_slot++)
    {
        const ii42_document_cow_record *document =
            &cleanup->document_block.records[local_slot];
        ii42_status status;

        if (!touched[local_slot])
        {
            continue;
        }
        stats->documents_examined++;
        if (scores[local_slot] <= 0.0f)
        {
            continue;
        }
        stats->positive_document_count++;
        status = ii42_topk_accumulator_offer(
            &cleanup->accumulator,
            scores[local_slot],
            (uint32) document->version.document_slot,
            document->version.born_sequence
        );
        if (status != II42_OK)
        {
            return status;
        }
    }
    return II42_OK;
}

static ii42_status
ii42_page_query_try_materialized_scoring(
    Relation index_relation,
    const ii42_segment_query_context *context,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    double average_document_length,
    ii42_page_query_stats *stats,
    bool *used_out
)
{
    uint64 materialized_bytes;
    size_t block_capacity;
    size_t block_count = 0;

    if (used_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *used_out = false;
    if (!ii42_page_query_materialization_budget(
            context,
            cleanup,
            term_count,
            &materialized_bytes,
            &block_capacity))
    {
        return II42_OK;
    }
    cleanup->materialized_terms = palloc0(
        term_count * sizeof(*cleanup->materialized_terms)
    );
    cleanup->materialized_term_count = term_count;
    cleanup->materialized_block_ids = palloc(
        block_capacity * sizeof(*cleanup->materialized_block_ids)
    );

    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        ii42_segment_query_term *materialized =
            &cleanup->materialized_terms[term_index];

        ii42_segment_query_term_init(materialized);
        ii42_segment_pages_load_query_term_from_plan(
            index_relation,
            context,
            &cleanup->terms[term_index].plan,
            materialized
        );
        if (materialized->term_id !=
                cleanup->terms[term_index].plan.term_id ||
            materialized->raw_document_frequency !=
                cleanup->terms[term_index].plan.raw_document_frequency)
        {
            return II42_ERR_FORMAT;
        }
        for (uint32 extent_index = 0;
             extent_index < materialized->extent_count;
             extent_index++)
        {
            const ii42_posting_extent *extent =
                &materialized->extents[extent_index].view;

            for (uint32 record_index = 0;
                 record_index < extent->block_count;
                 record_index++)
            {
                if (block_count >= block_capacity)
                {
                    return II42_ERR_FORMAT;
                }
                cleanup->materialized_block_ids[block_count++] =
                    extent->blocks[record_index].block_id;
            }
        }
    }
    qsort(
        cleanup->materialized_block_ids,
        block_count,
        sizeof(*cleanup->materialized_block_ids),
        ii42_page_query_compare_block_ids
    );
    cleanup->materialized_block_count = 0;
    for (size_t block_index = 0;
         block_index < block_count;
         block_index++)
    {
        if (cleanup->materialized_block_count == 0 ||
            cleanup->materialized_block_ids[block_index] !=
                cleanup->materialized_block_ids[
                    cleanup->materialized_block_count - 1])
        {
            cleanup->materialized_block_ids[
                cleanup->materialized_block_count++] =
                    cleanup->materialized_block_ids[block_index];
        }
    }
    for (size_t block_index = 0;
         block_index < cleanup->materialized_block_count;
         block_index++)
    {
        ii42_status status;

        stats->blocks_considered++;
        status = ii42_page_query_score_materialized_block(
            index_relation,
            context,
            cleanup,
            term_count,
            cleanup->materialized_block_ids[block_index],
            average_document_length,
            stats
        );
        if (status != II42_OK)
        {
            return status;
        }
        stats->blocks_scored++;
    }
    stats->materialized_query_bytes = materialized_bytes;
    stats->materialized_query_path = true;
    *used_out = true;
    return II42_OK;
}

static ii42_status
ii42_page_query_score_positive_documents(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    ii42_page_query_cleanup *cleanup,
    size_t term_count,
    size_t cursor_count,
    double average_document_length,
    ii42_page_query_stats *stats
)
{
    bool document_block_loaded = false;
    uint32 document_slot;
    size_t scoring_cursor_count = 0;
    ii42_status status;

    status = ii42_page_query_reset_cursors(
        index_relation,
        context,
        cleanup,
        term_count,
        cursor_count,
        false,
        &scoring_cursor_count,
        stats
    );
    if (status != II42_OK)
    {
        return status;
    }
    while (ii42_page_query_next_document(
        cleanup->cursors,
        scoring_cursor_count,
        &document_slot))
    {
        const ii42_document_cow_record *record;
        const ii42_page_query_l0_document *projected_document = NULL;
        float score = 0.0f;
        bool live;

        status = ii42_page_query_load_document(
            index_relation,
            context,
            document_slot,
            cleanup,
            &document_block_loaded,
            &record,
            stats
        );
        if (status != II42_OK)
        {
            return status;
        }
        live = ii42_page_query_document_is_live(record);
        if (projection != NULL)
        {
            projected_document = ii42_page_query_l0_find_document(
                projection,
                document_slot
            );
            if (live && projected_document != NULL &&
                projected_document->shadows_immutable)
            {
                live = false;
            }
        }
        stats->documents_examined++;
        for (size_t cursor_index = 0;
             cursor_index < scoring_cursor_count;
             cursor_index++)
        {
            ii42_page_query_cursor *cursor =
                &cleanup->cursors[cursor_index];
            ii42_page_query_term *term;
            const ii42_segment_query_run *run;

            if (cursor->exhausted ||
                cursor->block.document_slots[
                    cursor->posting_index
                ] != document_slot)
            {
                continue;
            }
            term = &cleanup->terms[cursor->term_index];
            run = &term->plan.runs[cursor->run_index];
            stats->postings_examined++;
            if (live)
            {
                if (run->kind ==
                    II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
                {
                    double tfc;

                    if (term->live_document_frequency == 0)
                    {
                        return II42_ERR_FORMAT;
                    }
                    tfc = ii42_score_tfc(
                        context->query_contract.params.method,
                        (double) cursor->block.values[
                            cursor->posting_index
                        ].term_frequency,
                        (double) record->version.document_length,
                        average_document_length,
                        context->query_contract.params.k1,
                        context->query_contract.params.b,
                        context->query_contract.params.delta
                    );
                    score += (float) (
                        (double) term->query_weight *
                        (term->idf * tfc -
                         (double) term->nonoccurrence)
                    );
                }
                else if (run->kind ==
                         II42_POSTING_EXTENT_SEMANTIC_IMPACT ||
                         run->kind ==
                         II42_POSTING_EXTENT_LEXICAL_IMPACT)
                {
                    score += term->query_weight *
                        cursor->block.values[
                            cursor->posting_index
                        ].impact;
                }
                else
                {
                    return II42_ERR_FORMAT;
                }
            }
            status = ii42_page_query_cursor_advance(
                index_relation,
                context,
                term,
                cursor,
                stats
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
        if (live && projected_document != NULL &&
            projected_document->live &&
            projected_document->contribution_count > 0)
        {
            float overlay_score = 0.0f;
            size_t projected_index = (size_t) (
                projected_document - projection->documents
            );

            status = ii42_page_query_score_l0_document(
                context,
                projection,
                projected_document,
                cleanup,
                average_document_length,
                &overlay_score
            );
            if (status != II42_OK)
            {
                return status;
            }
            score += overlay_score;
            cleanup->projection_document_seen[projected_index] = true;
        }
        if (live && score > 0.0f)
        {
            stats->positive_document_count++;
            status = ii42_topk_accumulator_offer(
                &cleanup->accumulator,
                score,
                document_slot,
                record->version.born_sequence
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
    }
    return II42_OK;
}

static ii42_status
ii42_page_query_score_remaining_l0_documents(
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    ii42_page_query_cleanup *cleanup,
    double average_document_length,
    ii42_page_query_stats *stats
)
{
    if (projection == NULL)
    {
        return II42_OK;
    }
    for (size_t document_index = 0;
         document_index < projection->document_count;
         document_index++)
    {
        const ii42_page_query_l0_document *document =
            &projection->documents[document_index];
        float score = 0.0f;
        ii42_status status;

        if (!document->live || document->contribution_count == 0 ||
            cleanup->projection_document_seen[document_index])
        {
            continue;
        }
        status = ii42_page_query_score_l0_document(
            context,
            projection,
            document,
            cleanup,
            average_document_length,
            &score
        );
        if (status != II42_OK)
        {
            return status;
        }
        cleanup->projection_document_seen[document_index] = true;
        stats->documents_examined++;
        if (score <= 0.0f)
        {
            continue;
        }
        stats->positive_document_count++;
        status = ii42_topk_accumulator_offer(
            &cleanup->accumulator,
            score,
            document->document_slot,
            document->born_sequence
        );
        if (status != II42_OK)
        {
            return status;
        }
    }
    return II42_OK;
}

static void
ii42_page_query_cleanup_free(ii42_page_query_cleanup *cleanup)
{
    if (cleanup == NULL)
    {
        return;
    }
    ii42_topk_accumulator_free(&cleanup->accumulator);
    if (cleanup->materialized_terms != NULL)
    {
        for (size_t term_index = 0;
             term_index < cleanup->materialized_term_count;
             term_index++)
        {
            ii42_segment_query_term_free(
                &cleanup->materialized_terms[term_index]
            );
        }
        pfree(cleanup->materialized_terms);
    }
    if (cleanup->materialized_block_ids != NULL)
    {
        pfree(cleanup->materialized_block_ids);
    }
    free(cleanup->projection_document_seen);
    free(cleanup->query_term_map);
    free(cleanup->warmup_cursor_snapshots);
    free(cleanup->warmup_blocks);
    free(cleanup->block_cursors);
    free(cleanup->cursors);
    free(cleanup->terms);
    pfree(cleanup);
}

ii42_status
ii42_page_query_positive_topk_projected(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_len,
    size_t k,
    ii42_topk_result *result_out,
    ii42_page_query_stats *stats_out
)
{
    ii42_page_query_cleanup *cleanup;
    ii42_page_query_stats stats;
    size_t term_capacity;
    size_t term_count = 0;
    size_t cursor_count = 0;
    bool live_frequency_required = false;
    uint64 visible_document_count;
    uint64 total_document_length;
    double average_document_length;
    double nonoccurrence_base_score = 0.0;
    ii42_status result_status = II42_OK;

    visible_document_count = projection == NULL
        ? context != NULL
            ? context->manifest.visible_document_count
            : 0
        : projection->visible_document_count;
    total_document_length = projection == NULL
        ? context != NULL
            ? context->manifest.total_document_length
            : 0
        : projection->total_document_length;
    if (index_relation == NULL || context == NULL || result_out == NULL ||
        stats_out == NULL || (query_len > 0 && query_ids == NULL) ||
        query_len > UINT32_MAX ||
        k > visible_document_count ||
        (projection != NULL && projection->term_count != query_len))
    {
        return II42_ERR_INVALID;
    }
    memset(result_out, 0, sizeof(*result_out));
    memset(stats_out, 0, sizeof(*stats_out));
    memset(&stats, 0, sizeof(stats));
    if (k == 0 || visible_document_count == 0)
    {
        stats_out->positive_topk_complete = k == 0;
        return II42_OK;
    }
    if (total_document_length == 0)
    {
        return II42_ERR_FORMAT;
    }

    term_capacity = query_len > 0 ? query_len : 1;
    cleanup = palloc0(sizeof(*cleanup));
    cleanup->terms = calloc(
        term_capacity,
        sizeof(*cleanup->terms)
    );
    if (cleanup->terms == NULL)
    {
        ii42_page_query_cleanup_free(cleanup);
        return II42_ERR_NOMEM;
    }
    cleanup->query_term_map = malloc(
        sizeof(*cleanup->query_term_map) * term_capacity
    );
    if (cleanup->query_term_map == NULL)
    {
        ii42_page_query_cleanup_free(cleanup);
        return II42_ERR_NOMEM;
    }
    for (size_t query_index = 0;
         query_index < term_capacity;
         query_index++)
    {
        cleanup->query_term_map[query_index] = UINT32_MAX;
    }
    if (projection != NULL && projection->document_count > 0)
    {
        cleanup->projection_document_seen = calloc(
            projection->document_count,
            sizeof(*cleanup->projection_document_seen)
        );
        if (cleanup->projection_document_seen == NULL)
        {
            ii42_page_query_cleanup_free(cleanup);
            return II42_ERR_NOMEM;
        }
    }
    for (size_t query_index = 0; query_index < query_len; query_index++)
    {
        float query_weight = query_weights == NULL
            ? 1.0f
            : query_weights[query_index];

        if (!isfinite(query_weight))
        {
            result_status = II42_ERR_INVALID;
            goto done;
        }
    }

    PG_TRY();
    {
        for (size_t query_index = 0;
             query_index < query_len;
             query_index++)
        {
            ii42_page_query_term *term;
            bool immutable_seen =
                query_ids[query_index] < context->manifest.vocab_size;
            bool projected_seen = projection != NULL &&
                (projection->terms[query_index].lexical_seen ||
                 projection->terms[query_index].semantic_seen);

            if (!immutable_seen && !projected_seen)
            {
                continue;
            }
            cleanup->query_term_map[query_index] = (uint32) term_count;
            term = &cleanup->terms[term_count++];
            term->query_index = (uint32) query_index;
            term->query_weight = query_weights == NULL
                ? 1.0f
                : query_weights[query_index];
            if (immutable_seen)
            {
                ii42_segment_pages_load_query_term_plan(
                    index_relation,
                    context,
                    query_ids[query_index],
                    &term->plan
                );
            }
            else
            {
                term->plan.term_id = query_ids[query_index];
            }
        }
        if (term_count == 0 &&
            (context->query_contract.flags &
             II42_QUERY_CONTRACT_FLAG_EMPTY_TOKEN) != 0)
        {
            ii42_page_query_term *term = &cleanup->terms[term_count++];

            term->query_index = UINT32_MAX;
            term->query_weight = 1.0f;
            ii42_segment_pages_load_query_term_plan(
                index_relation,
                context,
                context->query_contract.empty_token_id,
                &term->plan
            );
        }
    }
    PG_CATCH();
    {
        ii42_page_query_cleanup_free(cleanup);
        PG_RE_THROW();
    }
    PG_END_TRY();

    for (size_t term_index = 0;
         term_index < term_count;
         term_index++)
    {
        ii42_page_query_term *term = &cleanup->terms[term_index];

        if (projection != NULL && term->query_index != UINT32_MAX &&
            projection->terms[term->query_index].lexical_seen)
        {
            term->lexical_neutral_seen = true;
        }

        if ((size_t) term->plan.run_count > SIZE_MAX - cursor_count ||
            cursor_count + term->plan.run_count > UINT32_MAX)
        {
            result_status = II42_ERR_RANGE;
            goto done;
        }
        cursor_count += term->plan.run_count;
        for (uint32 run_index = 0;
             run_index < term->plan.run_count;
             run_index++)
        {
            ii42_posting_extent_kind kind =
                term->plan.runs[run_index].kind;

            if (kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
            {
                term->lexical_neutral_seen = true;
            }
            if (kind == II42_POSTING_EXTENT_LEXICAL_IMPACT)
            {
                term->lexical_impact_seen = true;
            }
        }
        live_frequency_required = live_frequency_required ||
            term->lexical_neutral_seen ||
            (term->lexical_impact_seen &&
             ii42_method_requires_nonoccurrence(
                 context->query_contract.params.method));
    }
    if (cursor_count > 0)
    {
        cleanup->cursors = calloc(
            cursor_count,
            sizeof(*cleanup->cursors)
        );
        if (cleanup->cursors == NULL)
        {
            result_status = II42_ERR_NOMEM;
            goto done;
        }
    }
    stats.query_term_count = (uint32) term_count;
    stats.query_run_count = (uint32) cursor_count;
    result_status = ii42_topk_accumulator_init(
        &cleanup->accumulator,
        k
    );
    if (result_status != II42_OK)
    {
        goto done;
    }
    average_document_length =
        (double) total_document_length /
        (double) visible_document_count;

    PG_TRY();
    {
        if (cursor_count > 0 && live_frequency_required)
        {
            if (projection == NULL &&
                context->manifest.visible_document_count ==
                    context->manifest.document_slot_count)
            {
                for (size_t term_index = 0;
                     term_index < term_count;
                     term_index++)
                {
                    cleanup->terms[term_index].
                        immutable_live_document_frequency =
                            cleanup->terms[term_index].
                                plan.raw_document_frequency;
                    cleanup->terms[term_index].live_document_frequency =
                        cleanup->terms[term_index].
                            plan.raw_document_frequency;
                }
            }
            else
            {
                result_status = ii42_page_query_count_live_frequencies(
                    index_relation,
                    context,
                    projection,
                    cleanup,
                    term_count,
                    cursor_count,
                    &stats
                );
            }
        }
        else if (projection != NULL)
        {
            for (size_t term_index = 0;
                 term_index < term_count;
                 term_index++)
            {
                ii42_page_query_term *term = &cleanup->terms[term_index];

                if (term->query_index != UINT32_MAX)
                {
                    term->live_document_frequency =
                        projection->terms[term->query_index].
                            lexical_document_frequency;
                }
            }
        }
        if (result_status == II42_OK)
        {
            result_status = ii42_page_query_prepare_term_statistics(
                context,
                visible_document_count,
                average_document_length,
                cleanup,
                term_count
            );
        }
        if (result_status == II42_OK &&
            ii42_method_requires_nonoccurrence(
                context->query_contract.params.method))
        {
            for (size_t term_index = 0;
                 term_index < term_count;
                 term_index++)
            {
                const ii42_page_query_term *term =
                    &cleanup->terms[term_index];

                nonoccurrence_base_score +=
                    (double) term->query_weight *
                    (double) term->nonoccurrence;
            }
            if (!isfinite(nonoccurrence_base_score) ||
                nonoccurrence_base_score > FLT_MAX ||
                nonoccurrence_base_score < -FLT_MAX)
            {
                result_status = II42_ERR_RANGE;
            }
            else
            {
                stats.nonoccurrence_base_score =
                    (float) nonoccurrence_base_score;
            }
        }
        if (result_status == II42_OK && cursor_count > 0)
        {
            if (projection == NULL)
            {
                bool materialized = false;

                result_status =
                    ii42_page_query_try_materialized_scoring(
                        index_relation,
                        context,
                        cleanup,
                        term_count,
                        average_document_length,
                        &stats,
                        &materialized
                    );
                if (result_status == II42_OK && !materialized)
                {
                    result_status =
                        ii42_page_query_score_positive_blocks(
                            index_relation,
                            context,
                            cleanup,
                            term_count,
                            cursor_count,
                            visible_document_count,
                            total_document_length,
                            average_document_length,
                            &stats
                        );
                }
            }
            else
            {
                result_status = ii42_page_query_score_positive_documents(
                    index_relation,
                    context,
                    projection,
                    cleanup,
                    term_count,
                    cursor_count,
                    average_document_length,
                    &stats
                );
            }
        }
        if (result_status == II42_OK)
        {
            result_status = ii42_page_query_score_remaining_l0_documents(
                context,
                projection,
                cleanup,
                average_document_length,
                &stats
            );
        }
        if (result_status == II42_OK)
        {
            result_status = ii42_topk_accumulator_finish(
                &cleanup->accumulator,
                true,
                result_out
            );
        }
        if (result_status == II42_OK &&
            stats.nonoccurrence_base_score != 0.0f)
        {
            for (size_t result_index = 0;
                 result_index < result_out->len;
                 result_index++)
            {
                result_out->scores[result_index] +=
                    stats.nonoccurrence_base_score;
            }
        }
    }
    PG_CATCH();
    {
        ii42_page_query_cleanup_free(cleanup);
        PG_RE_THROW();
    }
    PG_END_TRY();

done:
    if (result_status == II42_OK)
    {
        stats.positive_topk_complete = result_out->len == k;
        *stats_out = stats;
    }
    else
    {
        ii42_topk_result_free(result_out);
    }
    ii42_page_query_cleanup_free(cleanup);
    return result_status;
}

ii42_status
ii42_page_query_positive_topk(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_len,
    size_t k,
    ii42_topk_result *result_out,
    ii42_page_query_stats *stats_out
)
{
    return ii42_page_query_positive_topk_projected(
        index_relation,
        context,
        NULL,
        query_ids,
        query_weights,
        query_len,
        k,
        result_out,
        stats_out
    );
}

static bool
ii42_page_query_result_contains(
    const ii42_topk_result *result,
    uint32 document_slot
)
{
    for (size_t index = 0; index < result->len; index++)
    {
        if (result->doc_ids[index] == document_slot)
        {
            return true;
        }
    }
    return false;
}

static int
ii42_page_query_cmp_zero_candidate(const void *left, const void *right)
{
    const ii42_page_query_zero_candidate *a = left;
    const ii42_page_query_zero_candidate *b = right;

    if (a->born_sequence < b->born_sequence)
    {
        return -1;
    }
    if (a->born_sequence > b->born_sequence)
    {
        return 1;
    }
    if (a->document_slot < b->document_slot)
    {
        return -1;
    }
    if (a->document_slot > b->document_slot)
    {
        return 1;
    }
    return 0;
}

static void
ii42_page_query_free_zero_work(
    ii42_document_cow_record *cow_records,
    ii42_page_query_zero_candidate *candidates
)
{
    if (candidates != NULL)
    {
        pfree(candidates);
    }
    if (cow_records != NULL)
    {
        pfree(cow_records);
    }
}

static ii42_status
ii42_page_query_complete_zero_scores(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    size_t k,
    ii42_topk_result *result,
    ii42_page_query_stats *stats
)
{
    ii42_document_cow_record *cow_records = NULL;
    ii42_page_query_zero_candidate *candidates = NULL;
    ii42_document_cow_born_prefix_stats born_stats;
    uint64 visible_document_count = projection == NULL
        ? context->manifest.visible_document_count
        : projection->visible_document_count;
    size_t projection_count = projection == NULL
        ? 0
        : projection->document_count;
    size_t needed;
    size_t prefix_limit;
    size_t cow_record_count = 0;
    size_t candidate_capacity;
    size_t candidate_count = 0;
    uint32 *doc_ids;
    float *scores;

    if (result->len >= k)
    {
        stats->topk_complete = true;
        return II42_OK;
    }
    needed = k - result->len;
    if (needed > SIZE_MAX - result->len ||
        needed + result->len > SIZE_MAX - projection_count)
    {
        return II42_ERR_RANGE;
    }
    prefix_limit = needed + result->len + projection_count;
    if ((uint64) prefix_limit > context->manifest.visible_document_count)
    {
        prefix_limit = (size_t) context->manifest.visible_document_count;
    }
    if (prefix_limit > 0)
    {
        if (prefix_limit > MaxAllocSize / sizeof(*cow_records))
        {
            return II42_ERR_RANGE;
        }
        cow_records = palloc(sizeof(*cow_records) * prefix_limit);
    }
    memset(&born_stats, 0, sizeof(born_stats));
    ii42_segment_pages_load_live_born_prefix(
        index_relation,
        &context->root,
        &context->manifest,
        prefix_limit,
        cow_records,
        prefix_limit,
        &cow_record_count,
        &born_stats
    );
    if (cow_record_count > SIZE_MAX - projection_count)
    {
        ii42_page_query_free_zero_work(cow_records, NULL);
        return II42_ERR_RANGE;
    }
    candidate_capacity = cow_record_count + projection_count;
    if (candidate_capacity > 0)
    {
        if (candidate_capacity > MaxAllocSize / sizeof(*candidates))
        {
            ii42_page_query_free_zero_work(cow_records, NULL);
            return II42_ERR_RANGE;
        }
        candidates = palloc(sizeof(*candidates) * candidate_capacity);
    }

    for (size_t index = 0; index < cow_record_count; index++)
    {
        const ii42_document_cow_record *record = &cow_records[index];
        uint32 document_slot = (uint32) record->version.document_slot;
        const ii42_page_query_l0_document *projected_document =
            ii42_page_query_l0_find_document(projection, document_slot);

        if ((projected_document != NULL &&
             projected_document->shadows_immutable) ||
            ii42_page_query_result_contains(result, document_slot))
        {
            continue;
        }
        candidates[candidate_count].born_sequence =
            record->version.born_sequence;
        candidates[candidate_count].document_slot = document_slot;
        candidate_count++;
    }
    if (projection != NULL)
    {
        for (size_t index = 0; index < projection->document_count; index++)
        {
            const ii42_page_query_l0_document *document =
                &projection->documents[index];

            if (!document->live || !document->shadows_immutable ||
                ii42_page_query_result_contains(
                    result,
                    document->document_slot))
            {
                continue;
            }
            candidates[candidate_count].born_sequence =
                document->born_sequence;
            candidates[candidate_count].document_slot =
                document->document_slot;
            candidate_count++;
        }
    }
    if (candidate_count > 1)
    {
        qsort(
            candidates,
            candidate_count,
            sizeof(*candidates),
            ii42_page_query_cmp_zero_candidate
        );
    }

    doc_ids = realloc(result->doc_ids, sizeof(*doc_ids) * k);
    if (doc_ids == NULL)
    {
        ii42_page_query_free_zero_work(cow_records, candidates);
        return II42_ERR_NOMEM;
    }
    result->doc_ids = doc_ids;
    scores = realloc(result->scores, sizeof(*scores) * k);
    if (scores == NULL)
    {
        ii42_page_query_free_zero_work(cow_records, candidates);
        return II42_ERR_NOMEM;
    }
    result->scores = scores;
    for (size_t index = 0;
         index < candidate_count && result->len < k;
         index++)
    {
        result->doc_ids[result->len] = candidates[index].document_slot;
        result->scores[result->len] = stats->nonoccurrence_base_score;
        result->len++;
        stats->zero_score_documents_added++;
    }
    stats->zero_score_cow_objects_loaded = born_stats.objects_loaded;
    stats->zero_score_cow_records_examined = born_stats.records_examined;
    stats->zero_score_heap_peak = born_stats.heap_peak;
    stats->topk_complete = result->len == k && k <= visible_document_count;
    ii42_page_query_free_zero_work(cow_records, candidates);
    return stats->topk_complete ? II42_OK : II42_ERR_FORMAT;
}

ii42_status
ii42_page_query_topk_projected(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const ii42_page_query_l0_projection *projection,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_len,
    size_t k,
    ii42_topk_result *result_out,
    ii42_page_query_stats *stats_out
)
{
    ii42_status status = ii42_page_query_positive_topk_projected(
        index_relation,
        context,
        projection,
        query_ids,
        query_weights,
        query_len,
        k,
        result_out,
        stats_out
    );

    if (status != II42_OK)
    {
        return status;
    }
    if (result_out->len == k)
    {
        stats_out->topk_complete = true;
        return II42_OK;
    }
    status = ii42_page_query_complete_zero_scores(
        index_relation,
        context,
        projection,
        k,
        result_out,
        stats_out
    );
    if (status != II42_OK)
    {
        ii42_topk_result_free(result_out);
    }
    return status;
}

ii42_status
ii42_page_query_topk(
    Relation index_relation,
    const ii42_segment_query_context *context,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_len,
    size_t k,
    ii42_topk_result *result_out,
    ii42_page_query_stats *stats_out
)
{
    return ii42_page_query_topk_projected(
        index_relation,
        context,
        NULL,
        query_ids,
        query_weights,
        query_len,
        k,
        result_out,
        stats_out
    );
}
