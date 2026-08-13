#include "postgres.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "utils/backend_status.h"
#include "utils/memutils.h"

#include "ii42_am_accelerator.h"
#include "ii42_am_reclamation.h"
#include "ii42_segment_pages.h"
#include "ii42_semantic_accelerator_builder.h"

#define II42_AM_ACCELERATOR_MAX_DOCUMENT_SHIFT 12U
#define II42_AM_ACCELERATOR_FORWARD_TARGET_BYTES \
    (UINT64_C(8) * 1024 * 1024)
#define II42_AM_ACCELERATOR_FORWARD_HEADER_BYTES 64U
#define II42_AM_ACCELERATOR_CENTROID_FRACTION 0.02f
#define II42_AM_ACCELERATOR_MINIMUM_CLUSTER_SIZE 2U
#define II42_AM_ACCELERATOR_DOCUMENT_CUT 15U
#define II42_AM_ACCELERATOR_SUMMARY_ENERGY 0.10f
#define II42_AM_ACCELERATOR_RANDOM_SEED 1142U

double ii42_test_semantic_accelerator_posting_mass = 0.30;

typedef struct ii42_am_accelerator_forward_entry
{
    uint64 sort_key;
    double contribution;
} ii42_am_accelerator_forward_entry;

typedef struct ii42_am_accelerator_retained_document
{
    uint32 document_id;
    float impact;
} ii42_am_accelerator_retained_document;

StaticAssertDecl(
    sizeof(ii42_am_accelerator_forward_entry) == 16,
    "semantic accelerator transpose tuple must remain compact"
);

#define II42_AM_ACCELERATOR_FORWARD_ORDER_MAX UINT32_C(0x3fffffff)

static uint64
ii42_am_accelerator_forward_key(
    uint32 term_id,
    uint32 contribution_order,
    uint8 operation
)
{
    return ((uint64) term_id << 32) |
        ((uint64) contribution_order << 2) |
        (uint64) operation;
}

static uint32
ii42_am_accelerator_forward_term(
    const ii42_am_accelerator_forward_entry *entry
)
{
    return (uint32) (entry->sort_key >> 32);
}

static uint8
ii42_am_accelerator_forward_operation(
    const ii42_am_accelerator_forward_entry *entry
)
{
    return (uint8) (entry->sort_key & UINT64_C(3));
}

typedef struct ii42_am_accelerator_source
{
    uint64 authority_checksum;
    uint32 document_count;
    uint32 vocab_size;
    uint32 block_count;
    uint32 document_shift;
    uint32 documents_per_chunk;
    uint32 selected_count;
    uint32 forward_chunk_count;
    uint64 *document_offsets;
    uint32 *selected_terms;
    uint64 *selected_offsets;
    uint32 *selected_documents;
    uint32 *view_term_ids;
    float *view_impacts;
    uint32 view_capacity;
    uint8 *term_bytes;
    size_t term_size;
    uint8 *forward_bytes;
    size_t forward_size;
    ii42_am_accelerator_forward_entry *forward_entries;
    uint32 *chunk_offsets;
    uint32 *chunk_term_ids;
    uint8 *chunk_operations;
    double *chunk_contributions;
} ii42_am_accelerator_source;

static void
ii42_am_accelerator_source_init(ii42_am_accelerator_source *source)
{
    memset(source, 0, sizeof(*source));
}

static void
ii42_am_accelerator_source_free(ii42_am_accelerator_source *source)
{
    if (source == NULL)
    {
        return;
    }
    free(source->document_offsets);
    free(source->selected_terms);
    free(source->selected_offsets);
    free(source->selected_documents);
    free(source->view_term_ids);
    free(source->view_impacts);
    free(source->term_bytes);
    free(source->forward_bytes);
    free(source->forward_entries);
    free(source->chunk_offsets);
    free(source->chunk_term_ids);
    free(source->chunk_operations);
    free(source->chunk_contributions);
    ii42_am_accelerator_source_init(source);
}

static int
ii42_am_accelerator_compare_forward_entry(
    const void *left,
    const void *right
)
{
    const ii42_am_accelerator_forward_entry *a = left;
    const ii42_am_accelerator_forward_entry *b = right;

    return (a->sort_key > b->sort_key) - (a->sort_key < b->sort_key);
}

static bool
ii42_am_accelerator_retained_is_worse(
    const ii42_am_accelerator_retained_document *left,
    const ii42_am_accelerator_retained_document *right
)
{
    return left->impact < right->impact ||
        (left->impact == right->impact &&
         left->document_id > right->document_id);
}

static void
ii42_am_accelerator_retained_swap(
    ii42_am_accelerator_retained_document *left,
    ii42_am_accelerator_retained_document *right
)
{
    ii42_am_accelerator_retained_document temporary = *left;

    *left = *right;
    *right = temporary;
}

static void
ii42_am_accelerator_retained_sift_up(
    ii42_am_accelerator_retained_document *heap,
    uint32 position
)
{
    while (position > 0)
    {
        uint32 parent = (position - 1U) / 2U;

        if (!ii42_am_accelerator_retained_is_worse(
                &heap[position],
                &heap[parent]))
        {
            break;
        }
        ii42_am_accelerator_retained_swap(
            &heap[position],
            &heap[parent]
        );
        position = parent;
    }
}

static void
ii42_am_accelerator_retained_sift_down(
    ii42_am_accelerator_retained_document *heap,
    uint32 count
)
{
    uint32 position = 0;

    for (;;)
    {
        uint32 left = position * 2U + 1U;
        uint32 right = left + 1U;
        uint32 worst = position;

        if (left < count && ii42_am_accelerator_retained_is_worse(
                &heap[left],
                &heap[worst]))
        {
            worst = left;
        }
        if (right < count && ii42_am_accelerator_retained_is_worse(
                &heap[right],
                &heap[worst]))
        {
            worst = right;
        }
        if (worst == position)
        {
            break;
        }
        ii42_am_accelerator_retained_swap(
            &heap[position],
            &heap[worst]
        );
        position = worst;
    }
}

static void
ii42_am_accelerator_retained_offer(
    ii42_am_accelerator_retained_document *heap,
    uint32 *count,
    uint32 document_id,
    double contribution
)
{
    ii42_am_accelerator_retained_document candidate;

    candidate.document_id = document_id;
    candidate.impact = contribution > FLT_MAX
        ? FLT_MAX
        : (float) contribution;
    if (*count < II42_SEMANTIC_ACCELERATOR_RETAINED_DOCUMENT_CAP)
    {
        heap[*count] = candidate;
        ii42_am_accelerator_retained_sift_up(heap, *count);
        (*count)++;
        return;
    }
    if (!ii42_am_accelerator_retained_is_worse(&heap[0], &candidate))
    {
        return;
    }
    heap[0] = candidate;
    ii42_am_accelerator_retained_sift_down(heap, *count);
}

static int
ii42_am_accelerator_compare_retained_document(
    const void *left,
    const void *right
)
{
    const ii42_am_accelerator_retained_document *a = left;
    const ii42_am_accelerator_retained_document *b = right;

    return a->document_id < b->document_id
        ? -1
        : a->document_id > b->document_id ? 1 : 0;
}

static ii42_status
ii42_am_accelerator_next_forward_term(
    const ii42_am_accelerator_source *source,
    uint64 end,
    uint64 *position_io,
    uint32 *term_id_out,
    double *contribution_out
)
{
    uint64 position;
    uint32 term_id;
    double contribution = 0.0;

    if (source == NULL || position_io == NULL || term_id_out == NULL ||
        contribution_out == NULL || *position_io >= end)
    {
        return II42_ERR_INVALID;
    }
    position = *position_io;
    term_id = ii42_am_accelerator_forward_term(
        &source->forward_entries[position]
    );
    do
    {
        contribution += source->forward_entries[position].contribution;
        position++;
    }
    while (position < end &&
           ii42_am_accelerator_forward_term(
               &source->forward_entries[position]
           ) == term_id);
    if (!isfinite(contribution))
    {
        return II42_ERR_RANGE;
    }
    *position_io = position;
    *term_id_out = term_id;
    *contribution_out = contribution;
    return II42_OK;
}

static ii42_status
ii42_am_accelerator_choose_document_shift(
    ii42_am_accelerator_source *source
)
{
    uint32 shift;

    if (source == NULL || source->document_count == 0 ||
        source->document_offsets == NULL)
    {
        return II42_ERR_INVALID;
    }
    for (shift = II42_AM_ACCELERATOR_MAX_DOCUMENT_SHIFT;
         shift > 0;
         shift--)
    {
        uint32 documents_per_chunk = UINT32_C(1) << shift;
        bool fits = true;

        for (uint32 first_document = 0;
             first_document < source->document_count;)
        {
            uint32 document_count = Min(
                documents_per_chunk,
                source->document_count - first_document
            );
            uint64 posting_count =
                source->document_offsets[first_document + document_count] -
                source->document_offsets[first_document];
            uint64 object_bytes =
                II42_AM_ACCELERATOR_FORWARD_HEADER_BYTES +
                ((uint64) document_count + 1U) * sizeof(uint32) +
                posting_count * (
                    sizeof(uint32) + sizeof(uint8) + sizeof(double)
                );

            if (object_bytes > II42_AM_ACCELERATOR_FORWARD_TARGET_BYTES ||
                object_bytes > (uint64) MaxAllocSize)
            {
                fits = false;
                break;
            }
            first_document += document_count;
        }
        if (fits)
        {
            uint64 block_count =
                ((uint64) source->document_count +
                 documents_per_chunk - 1U) >> shift;

            if (block_count == 0 || block_count > UINT32_MAX)
            {
                return II42_ERR_RANGE;
            }
            source->document_shift = shift;
            source->documents_per_chunk = documents_per_chunk;
            source->block_count = (uint32) block_count;
            source->forward_chunk_count = source->block_count;
            return II42_OK;
        }
    }
    return II42_ERR_RANGE;
}

static ii42_status
ii42_am_accelerator_finalize_forward(
    ii42_am_accelerator_source *source
)
{
    uint32 *document_frequencies = NULL;
    int32 *selected_map = NULL;
    ii42_am_accelerator_retained_document *retained_documents = NULL;
    uint32 *retained_counts = NULL;
    uint64 retained_capacity = 0;
    float actual_mass = 0.0f;
    ii42_status status = II42_OK;

    document_frequencies = calloc(
        source->vocab_size,
        sizeof(*document_frequencies)
    );
    if (document_frequencies == NULL)
    {
        return II42_ERR_NOMEM;
    }
    for (uint32 document = 0; document < source->document_count; document++)
    {
        uint64 start = source->document_offsets[document];
        uint64 end = source->document_offsets[document + 1U];

        if (end < start || end - start > SIZE_MAX)
        {
            status = II42_ERR_RANGE;
            goto cleanup;
        }
        if (end > start)
        {
            qsort(
                &source->forward_entries[start],
                (size_t) (end - start),
                sizeof(*source->forward_entries),
                ii42_am_accelerator_compare_forward_entry
            );
            for (uint64 position = start; position < end;)
            {
                uint32 term_id;
                double contribution;

                status = ii42_am_accelerator_next_forward_term(
                    source,
                    end,
                    &position,
                    &term_id,
                    &contribution
                );
                if (status != II42_OK || term_id >= source->vocab_size ||
                    document_frequencies[term_id] == UINT32_MAX)
                {
                    status = status == II42_OK ? II42_ERR_RANGE : status;
                    goto cleanup;
                }
                if (contribution <= 0.0)
                {
                    continue;
                }
                document_frequencies[term_id]++;
            }
        }
    }
    status = ii42_am_accelerator_choose_document_shift(source);
    if (status != II42_OK)
    {
        goto cleanup;
    }
    status = ii42_semantic_accelerator_select_terms(
        document_frequencies,
        source->vocab_size,
        (float) ii42_test_semantic_accelerator_posting_mass,
        &source->selected_terms,
        &source->selected_count,
        &actual_mass
    );
    if (status != II42_OK || source->selected_count == 0)
    {
        status = status == II42_OK ? II42_ERR_FORMAT : status;
        goto cleanup;
    }
    selected_map = malloc(
        (size_t) source->vocab_size * sizeof(*selected_map)
    );
    source->selected_offsets = calloc(
        (size_t) source->selected_count + 1U,
        sizeof(*source->selected_offsets)
    );
    if (selected_map == NULL || source->selected_offsets == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32 term = 0; term < source->vocab_size; term++)
    {
        selected_map[term] = -1;
    }
    retained_capacity = (uint64) source->selected_count *
        II42_SEMANTIC_ACCELERATOR_RETAINED_DOCUMENT_CAP;
    if (retained_capacity > SIZE_MAX / sizeof(*retained_documents))
    {
        status = II42_ERR_RANGE;
        goto cleanup;
    }
    retained_documents = calloc(
        (size_t) retained_capacity,
        sizeof(*retained_documents)
    );
    retained_counts = calloc(
        source->selected_count,
        sizeof(*retained_counts)
    );
    if (retained_documents == NULL || retained_counts == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32 selected = 0; selected < source->selected_count; selected++)
    {
        uint32 term_id = source->selected_terms[selected];

        selected_map[term_id] = (int32) selected;
    }
    for (uint32 document = 0; document < source->document_count; document++)
    {
        uint64 position = source->document_offsets[document];
        uint64 end = source->document_offsets[document + 1U];

        while (position < end)
        {
            uint32 term_id;
            double contribution;
            int32 selected;

            status = ii42_am_accelerator_next_forward_term(
                source,
                end,
                &position,
                &term_id,
                &contribution
            );
            if (status != II42_OK || term_id >= source->vocab_size)
            {
                status = status == II42_OK ? II42_ERR_RANGE : status;
                goto cleanup;
            }
            selected = selected_map[term_id];
            if (selected >= 0 && contribution > 0.0)
            {
                ii42_am_accelerator_retained_offer(
                    &retained_documents[
                        (size_t) selected *
                        II42_SEMANTIC_ACCELERATOR_RETAINED_DOCUMENT_CAP
                    ],
                    &retained_counts[selected],
                    document,
                    contribution
                );
            }
        }
    }
    for (uint32 selected = 0; selected < source->selected_count; selected++)
    {
        if (UINT64_MAX - source->selected_offsets[selected] <
            retained_counts[selected])
        {
            status = II42_ERR_RANGE;
            goto cleanup;
        }
        source->selected_offsets[selected + 1U] =
            source->selected_offsets[selected] + retained_counts[selected];
    }
    if (source->selected_offsets[source->selected_count] >
        SIZE_MAX / sizeof(*source->selected_documents))
    {
        status = II42_ERR_RANGE;
        goto cleanup;
    }
    source->selected_documents = malloc(
        (size_t) source->selected_offsets[source->selected_count] *
            sizeof(*source->selected_documents)
    );
    if (source->selected_documents == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32 selected = 0; selected < source->selected_count; selected++)
    {
        ii42_am_accelerator_retained_document *heap =
            &retained_documents[
                (size_t) selected *
                II42_SEMANTIC_ACCELERATOR_RETAINED_DOCUMENT_CAP
            ];

        qsort(
            heap,
            retained_counts[selected],
            sizeof(*heap),
            ii42_am_accelerator_compare_retained_document
        );
        for (uint32 item = 0; item < retained_counts[selected]; item++)
        {
            source->selected_documents[
                source->selected_offsets[selected] + item
            ] = heap[item].document_id;
        }
    }
cleanup:
    free(document_frequencies);
    free(selected_map);
    free(retained_documents);
    free(retained_counts);
    return status;
}

static ii42_status
ii42_am_accelerator_read_document(
    void *context,
    uint32 document_id,
    ii42_semantic_accelerator_document_view *view_out
)
{
    ii42_am_accelerator_source *source = context;
    uint64 position;
    uint64 end;
    uint64 required;
    uint32 count = 0;

    if (source == NULL || view_out == NULL ||
        document_id >= source->document_count)
    {
        return II42_ERR_INVALID;
    }
    memset(view_out, 0, sizeof(*view_out));
    position = source->document_offsets[document_id];
    end = source->document_offsets[document_id + 1U];
    if (end < position || end - position > UINT32_MAX)
    {
        return II42_ERR_RANGE;
    }
    required = end - position;
    if (required > source->view_capacity)
    {
        uint32 *next_term_ids;
        float *next_impacts;

        next_term_ids = realloc(
            source->view_term_ids,
            (size_t) required * sizeof(*next_term_ids)
        );
        if (next_term_ids == NULL)
        {
            return II42_ERR_NOMEM;
        }
        source->view_term_ids = next_term_ids;
        next_impacts = realloc(
            source->view_impacts,
            (size_t) required * sizeof(*next_impacts)
        );
        if (next_impacts == NULL)
        {
            return II42_ERR_NOMEM;
        }
        source->view_impacts = next_impacts;
        source->view_capacity = (uint32) required;
    }
    while (position < end)
    {
        uint32 term_id;
        double contribution;
        float impact;
        ii42_status status = ii42_am_accelerator_next_forward_term(
            source,
            end,
            &position,
            &term_id,
            &contribution
        );

        if (status != II42_OK || term_id >= source->vocab_size)
        {
            return status == II42_OK ? II42_ERR_RANGE : status;
        }
        if (contribution <= 0.0)
        {
            continue;
        }
        impact = contribution > FLT_MAX ? FLT_MAX : (float) contribution;
        if (!isfinite(impact) || impact <= 0.0f)
        {
            continue;
        }
        source->view_term_ids[count] = term_id;
        source->view_impacts[count] = impact;
        count++;
    }
    if (count == 0)
    {
        return II42_ERR_FORMAT;
    }
    view_out->term_ids = source->view_term_ids;
    view_out->impacts = source->view_impacts;
    view_out->term_count = count;
    return II42_OK;
}

static ii42_status
ii42_am_accelerator_snapshot_contribution(
    const ii42_segment_storage_snapshot *snapshot,
    const ii42_posting_extent *extent,
    uint64 posting_index,
    double average_document_length,
    double idf,
    double nonoccurrence,
    uint32 *document_out,
    double *contribution_out
)
{
    uint32 local_document;
    uint64 global_document;
    double contribution;

    if (snapshot == NULL || extent == NULL || document_out == NULL ||
        contribution_out == NULL ||
        posting_index >= extent->len || extent->indices == NULL)
    {
        return II42_ERR_INVALID;
    }
    local_document = extent->indices[posting_index];
    if (local_document >= extent->local_document_count)
    {
        return II42_ERR_FORMAT;
    }
    global_document = extent->document_id_map == NULL
        ? (uint64) extent->document_id_base + local_document
        : extent->document_id_map[local_document];
    if (global_document >= snapshot->manifest.document_slot_count ||
        global_document >= snapshot->index_metadata.num_docs)
    {
        return II42_ERR_RANGE;
    }
    if (extent->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
    {
        uint32 term_frequency = extent->term_frequencies == NULL
            ? extent->values[posting_index].term_frequency
            : extent->term_frequencies[posting_index];
        double tfc;

        if (term_frequency == 0 || snapshot->index_metadata.doc_lengths == NULL)
        {
            return II42_ERR_FORMAT;
        }
        tfc = ii42_score_tfc(
            snapshot->index_metadata.params.method,
            (double) term_frequency,
            snapshot->index_metadata.doc_lengths[global_document],
            average_document_length,
            snapshot->index_metadata.params.k1,
            snapshot->index_metadata.params.b,
            snapshot->index_metadata.params.delta
        );
        contribution = idf * tfc;
        if (ii42_method_requires_nonoccurrence(
                snapshot->index_metadata.params.method))
        {
            contribution -= nonoccurrence;
        }
    }
    else if (extent->kind == II42_POSTING_EXTENT_LEXICAL_IMPACT ||
             extent->kind == II42_POSTING_EXTENT_SEMANTIC_IMPACT)
    {
        contribution = extent->data == NULL
            ? extent->values[posting_index].impact
            : extent->data[posting_index];
    }
    else
    {
        return II42_ERR_FORMAT;
    }
    if (!isfinite(contribution))
    {
        return II42_ERR_RANGE;
    }
    *document_out = (uint32) global_document;
    *contribution_out = contribution;
    return II42_OK;
}

static ii42_status
ii42_am_accelerator_source_build_snapshot(
    const ii42_segment_storage_snapshot *snapshot,
    ii42_am_accelerator_source *source
)
{
    uint32 *document_counts = NULL;
    uint64 *document_cursors = NULL;
    uint8 *retired_documents = NULL;
    uint64 forward_posting_count;
    double average_document_length;
    ii42_status status = II42_OK;

    if (snapshot == NULL || source == NULL ||
        snapshot->manifest.document_slot_count == 0 ||
        snapshot->manifest.document_slot_count > UINT32_MAX ||
        snapshot->manifest.vocab_size == 0 ||
        snapshot->read_view.terms == NULL ||
        snapshot->read_view.vocab_size != snapshot->manifest.vocab_size ||
        snapshot->index_metadata.num_docs !=
            snapshot->manifest.document_slot_count ||
        snapshot->corpus_stats.document_count == 0 ||
        snapshot->corpus_stats.total_document_length == 0)
    {
        return II42_ERR_INVALID;
    }
    source->document_count = (uint32) snapshot->manifest.document_slot_count;
    source->vocab_size = snapshot->manifest.vocab_size;
    status = ii42_segment_manifest_authority_checksum(
        &snapshot->manifest,
        &source->authority_checksum
    );
    if (status != II42_OK)
    {
        return status;
    }
    document_counts = calloc(source->document_count, sizeof(*document_counts));
    retired_documents = calloc(
        ((size_t) source->document_count + 7U) / 8U,
        1
    );
    source->document_offsets = calloc(
        (size_t) source->document_count + 1U,
        sizeof(*source->document_offsets)
    );
    if (document_counts == NULL || retired_documents == NULL ||
        source->document_offsets == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32 retired = 0;
         retired < snapshot->retired_document_count;
         retired++)
    {
        uint32 document = snapshot->retired_document_ids[retired];

        if (document >= source->document_count)
        {
            status = II42_ERR_FORMAT;
            goto cleanup;
        }
        retired_documents[document >> 3] |=
            (uint8) (UINT8_C(1) << (document & 7U));
    }
    average_document_length =
        (double) snapshot->corpus_stats.total_document_length /
        (double) snapshot->corpus_stats.document_count;
    for (uint32 term_id = 0; term_id < source->vocab_size; term_id++)
    {
        const ii42_term_extent_list *list =
            &snapshot->read_view.terms[term_id];
        uint32 live_document_frequency = 0;
        double idf = 0.0;
        double nonoccurrence = 0.0;

        status = ii42_term_live_document_frequency(
            &snapshot->index_metadata,
            &snapshot->corpus_stats,
            snapshot->read_view.terms,
            term_id,
            snapshot->retired_document_ids,
            snapshot->retired_document_count,
            &live_document_frequency
        );
        if (status != II42_OK)
        {
            goto cleanup;
        }
        if (live_document_frequency > 0)
        {
            idf = ii42_score_idf(
                snapshot->index_metadata.params.idf_method,
                live_document_frequency,
                snapshot->corpus_stats.document_count
            );
            if (ii42_method_requires_nonoccurrence(
                    snapshot->index_metadata.params.method))
            {
                nonoccurrence = idf * ii42_score_tfc(
                    snapshot->index_metadata.params.method,
                    0.0,
                    0.0,
                    average_document_length,
                    snapshot->index_metadata.params.k1,
                    snapshot->index_metadata.params.b,
                    snapshot->index_metadata.params.delta
                );
            }
        }
        for (size_t extent_index = 0;
             extent_index < list->len;
             extent_index++)
        {
            const ii42_posting_extent *extent = &list->extents[extent_index];

            for (uint64 posting = 0; posting < extent->len; posting++)
            {
                uint32 document;
                double contribution;

                status = ii42_am_accelerator_snapshot_contribution(
                    snapshot,
                    extent,
                    posting,
                    average_document_length,
                    idf,
                    nonoccurrence,
                    &document,
                    &contribution
                );
                if (status != II42_OK)
                {
                    goto cleanup;
                }
                if ((retired_documents[document >> 3] &
                     (UINT8_C(1) << (document & 7U))) != 0 ||
                    contribution == 0.0)
                {
                    continue;
                }
                if (document_counts[document] == UINT32_MAX)
                {
                    status = II42_ERR_RANGE;
                    goto cleanup;
                }
                document_counts[document]++;
            }
        }
        if ((term_id & UINT32_C(1023)) == 0)
        {
            CHECK_FOR_INTERRUPTS();
        }
    }
    for (uint32 document = 0; document < source->document_count; document++)
    {
        source->document_offsets[document + 1U] =
            source->document_offsets[document] + document_counts[document];
        if (source->document_offsets[document + 1U] <
            source->document_offsets[document])
        {
            status = II42_ERR_RANGE;
            goto cleanup;
        }
    }
    forward_posting_count = source->document_offsets[source->document_count];
    if (forward_posting_count >
        SIZE_MAX / sizeof(*source->forward_entries))
    {
        status = II42_ERR_RANGE;
        goto cleanup;
    }
    source->forward_entries = malloc(
        (size_t) forward_posting_count * sizeof(*source->forward_entries)
    );
    document_cursors = malloc(
        (size_t) source->document_count * sizeof(*document_cursors)
    );
    if ((forward_posting_count > 0 && source->forward_entries == NULL) ||
        document_cursors == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    memcpy(
        document_cursors,
        source->document_offsets,
        (size_t) source->document_count * sizeof(*document_cursors)
    );
    for (uint32 term_id = 0; term_id < source->vocab_size; term_id++)
    {
        const ii42_term_extent_list *list =
            &snapshot->read_view.terms[term_id];
        uint32 live_document_frequency = 0;
        double idf = 0.0;
        double nonoccurrence = 0.0;

        status = ii42_term_live_document_frequency(
            &snapshot->index_metadata,
            &snapshot->corpus_stats,
            snapshot->read_view.terms,
            term_id,
            snapshot->retired_document_ids,
            snapshot->retired_document_count,
            &live_document_frequency
        );
        if (status != II42_OK)
        {
            goto cleanup;
        }
        if (live_document_frequency > 0)
        {
            idf = ii42_score_idf(
                snapshot->index_metadata.params.idf_method,
                live_document_frequency,
                snapshot->corpus_stats.document_count
            );
            if (ii42_method_requires_nonoccurrence(
                    snapshot->index_metadata.params.method))
            {
                nonoccurrence = idf * ii42_score_tfc(
                    snapshot->index_metadata.params.method,
                    0.0,
                    0.0,
                    average_document_length,
                    snapshot->index_metadata.params.k1,
                    snapshot->index_metadata.params.b,
                    snapshot->index_metadata.params.delta
                );
            }
        }
        for (size_t extent_index = 0;
             extent_index < list->len;
             extent_index++)
        {
            const ii42_posting_extent *extent = &list->extents[extent_index];

            for (uint64 posting = 0; posting < extent->len; posting++)
            {
                ii42_am_accelerator_forward_entry *entry;
                uint32 document;
                double contribution;

                if (extent_index >
                    II42_AM_ACCELERATOR_FORWARD_ORDER_MAX)
                {
                    status = II42_ERR_RANGE;
                    goto cleanup;
                }
                status = ii42_am_accelerator_snapshot_contribution(
                    snapshot,
                    extent,
                    posting,
                    average_document_length,
                    idf,
                    nonoccurrence,
                    &document,
                    &contribution
                );
                if (status != II42_OK)
                {
                    goto cleanup;
                }
                if ((retired_documents[document >> 3] &
                     (UINT8_C(1) << (document & 7U))) != 0 ||
                    contribution == 0.0)
                {
                    continue;
                }
                entry = &source->forward_entries[
                    document_cursors[document]++
                ];
                entry->sort_key = ii42_am_accelerator_forward_key(
                    term_id,
                    (uint32) extent_index,
                    extent->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL
                        ? II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT
                        : II42_SEMANTIC_FORWARD_FLOAT_IMPACT
                );
                entry->contribution = contribution;
            }
        }
        if ((term_id & UINT32_C(1023)) == 0)
        {
            CHECK_FOR_INTERRUPTS();
        }
    }
    for (uint32 document = 0; document < source->document_count; document++)
    {
        if (document_cursors[document] !=
            source->document_offsets[document + 1U])
        {
            status = II42_ERR_RANGE;
            goto cleanup;
        }
    }
    status = ii42_am_accelerator_finalize_forward(source);

cleanup:
    free(document_counts);
    free(document_cursors);
    free(retired_documents);
    if (status != II42_OK)
    {
        ii42_am_accelerator_source_free(source);
    }
    return status;
}

static ii42_status
ii42_am_accelerator_produce_term(
    void *context,
    uint32 artifact_index,
    ii42_semantic_accelerator_term_artifact *artifact_out
)
{
    ii42_am_accelerator_source *source = context;
    ii42_semantic_accelerator_builder_options options;
    ii42_semantic_accelerator_owned_term term;
    uint64 start;
    uint64 end;
    ii42_status status;

    if (source == NULL || artifact_out == NULL ||
        artifact_index >= source->selected_count)
    {
        return II42_ERR_INVALID;
    }
    free(source->term_bytes);
    source->term_bytes = NULL;
    source->term_size = 0;
    start = source->selected_offsets[artifact_index];
    end = source->selected_offsets[artifact_index + 1U];
    if (end <= start || end - start > UINT32_MAX)
    {
        return end <= start ? II42_ERR_FORMAT : II42_ERR_RANGE;
    }
    ii42_semantic_accelerator_owned_term_init(&term);
    options.centroid_fraction = II42_AM_ACCELERATOR_CENTROID_FRACTION;
    options.minimum_cluster_size =
        II42_AM_ACCELERATOR_MINIMUM_CLUSTER_SIZE;
    options.document_cut = II42_AM_ACCELERATOR_DOCUMENT_CUT;
    options.summary_energy = II42_AM_ACCELERATOR_SUMMARY_ENERGY;
    options.random_seed = II42_AM_ACCELERATOR_RANDOM_SEED;
    status = ii42_semantic_accelerator_build_term(
        source->selected_terms[artifact_index],
        &source->selected_documents[start],
        (uint32) (end - start),
        &options,
        ii42_am_accelerator_read_document,
        source,
        &term
    );
    if (status != II42_OK)
    {
        ii42_semantic_accelerator_owned_term_free(&term);
        return status;
    }
    status = ii42_semantic_accelerator_term_serialize(
        source->authority_checksum,
        source->document_count,
        &term.input,
        &source->term_bytes,
        &source->term_size
    );
    ii42_semantic_accelerator_owned_term_free(&term);
    if (status != II42_OK || source->term_size > MaxAllocSize)
    {
        free(source->term_bytes);
        source->term_bytes = NULL;
        source->term_size = 0;
        return status == II42_OK ? II42_ERR_RANGE : status;
    }
    artifact_out->term_id = source->selected_terms[artifact_index];
    artifact_out->bytes = source->term_bytes;
    artifact_out->size = (Size) source->term_size;
    return II42_OK;
}

static ii42_status
ii42_am_accelerator_produce_forward(
    void *context,
    uint32 artifact_index,
    ii42_semantic_forward_artifact *artifact_out
)
{
    ii42_am_accelerator_source *source = context;
    ii42_semantic_forward_chunk chunk;
    uint32 first_document;
    uint32 document_count;
    uint64 first_posting;
    uint64 last_posting;
    uint32 posting_count;
    ii42_status status;

    if (source == NULL || artifact_out == NULL ||
        artifact_index >= source->forward_chunk_count)
    {
        return II42_ERR_INVALID;
    }
    free(source->forward_bytes);
    free(source->chunk_offsets);
    free(source->chunk_term_ids);
    free(source->chunk_operations);
    free(source->chunk_contributions);
    source->forward_bytes = NULL;
    source->chunk_offsets = NULL;
    source->chunk_term_ids = NULL;
    source->chunk_operations = NULL;
    source->chunk_contributions = NULL;
    source->forward_size = 0;
    first_document = artifact_index << source->document_shift;
    document_count = Min(
        source->documents_per_chunk,
        source->document_count - first_document
    );
    first_posting = source->document_offsets[first_document];
    last_posting = source->document_offsets[
        first_document + document_count
    ];
    if (last_posting < first_posting ||
        last_posting - first_posting > UINT32_MAX)
    {
        return II42_ERR_RANGE;
    }
    posting_count = (uint32) (last_posting - first_posting);
    source->chunk_offsets = malloc(
        ((size_t) document_count + 1U) *
        sizeof(*source->chunk_offsets)
    );
    if (posting_count > 0)
    {
        source->chunk_term_ids = malloc(
            (size_t) posting_count * sizeof(*source->chunk_term_ids)
        );
        source->chunk_operations = malloc(
            (size_t) posting_count * sizeof(*source->chunk_operations)
        );
        source->chunk_contributions = malloc(
            (size_t) posting_count * sizeof(*source->chunk_contributions)
        );
    }
    if (source->chunk_offsets == NULL ||
        (posting_count > 0 &&
         (source->chunk_term_ids == NULL ||
          source->chunk_operations == NULL ||
          source->chunk_contributions == NULL)))
    {
        return II42_ERR_NOMEM;
    }
    for (uint32 document = 0; document <= document_count; document++)
    {
        uint64 offset = source->document_offsets[
            first_document + document
        ] - first_posting;

        if (offset > UINT32_MAX)
        {
            return II42_ERR_RANGE;
        }
        source->chunk_offsets[document] = (uint32) offset;
    }
    for (uint32 posting = 0; posting < posting_count; posting++)
    {
        const ii42_am_accelerator_forward_entry *entry =
            &source->forward_entries[first_posting + posting];

        source->chunk_term_ids[posting] =
            ii42_am_accelerator_forward_term(entry);
        source->chunk_operations[posting] =
            ii42_am_accelerator_forward_operation(entry);
        source->chunk_contributions[posting] = entry->contribution;
    }
    ii42_semantic_forward_chunk_init(&chunk);
    chunk.source_authority_checksum = source->authority_checksum;
    chunk.first_document = first_document;
    chunk.document_count = document_count;
    chunk.posting_count = posting_count;
    chunk.row_offsets = source->chunk_offsets;
    chunk.term_ids = source->chunk_term_ids;
    chunk.operations = source->chunk_operations;
    chunk.contributions = source->chunk_contributions;
    status = ii42_semantic_forward_chunk_serialize(
        &chunk,
        &source->forward_bytes,
        &source->forward_size
    );
    if (status != II42_OK || source->forward_size > MaxAllocSize)
    {
        free(source->forward_bytes);
        source->forward_bytes = NULL;
        source->forward_size = 0;
        return status == II42_OK ? II42_ERR_RANGE : status;
    }
    artifact_out->first_document = first_document;
    artifact_out->document_count = document_count;
    artifact_out->bytes = source->forward_bytes;
    artifact_out->size = (Size) source->forward_size;
    return II42_OK;
}

bool
ii42_am_prepare_converged_accelerator(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_storage_snapshot *snapshot,
    ii42_segment_page_reuse_arena *reuse_arena,
    volatile bool *reader_fence_locked_out,
    ii42_segment_manifest *next_manifest,
    ii42_segment_cow_result *result_out
)
{
    ii42_am_accelerator_source source;
    ii42_segment_cow_write_outcome write_outcome;
    ii42_status status;
    bool prepared = false;

    if (index_relation == NULL || root == NULL || snapshot == NULL ||
        reuse_arena == NULL || reader_fence_locked_out == NULL ||
        next_manifest == NULL || result_out == NULL ||
        root->root_id != snapshot->root.root_id ||
        !ii42_segment_object_ref_equal(
            &root->manifest,
            &snapshot->root.manifest) ||
        root->active_l0.record_count != 0 ||
        root->pending_l0.record_count != 0 ||
        (snapshot->manifest.flags &
         II42_SEGMENT_MANIFEST_FLAG_SAE) == 0)
    {
        return false;
    }
    *reader_fence_locked_out = false;
    ii42_am_accelerator_source_init(&source);
    PG_TRY();
    {
        pgstat_report_activity(
            STATE_RUNNING,
            "ii42 maintenance: prepare semantic query accelerator"
        );
        status = ii42_am_accelerator_source_build_snapshot(
            snapshot,
            &source
        );
        if (status != II42_OK)
        {
            ereport(
                ERROR,
                (
                    errmsg(
                        "failed to prepare converged ii42 accelerator"
                    ),
                    errdetail(
                        "Validation failed: %s.",
                        ii42_strerror(status)
                    )
                )
            );
        }
        pgstat_report_activity(
            STATE_RUNNING,
            "ii42 maintenance: publish semantic query accelerator"
        );
        write_outcome =
            ii42_segment_pages_write_semantic_accelerator_complete_stream_fork(
                index_relation,
                MAIN_FORKNUM,
                root,
                &snapshot->manifest,
                source.selected_count,
                ii42_am_accelerator_produce_term,
                &source,
                source.forward_chunk_count,
                source.document_shift,
                ii42_am_accelerator_produce_forward,
                &source,
                NULL,
                next_manifest,
                result_out
            );
        if (write_outcome ==
                II42_SEGMENT_COW_WRITE_READER_FENCE_REQUIRED ||
            write_outcome ==
                II42_SEGMENT_COW_WRITE_PREPARED_READER_FENCE_REQUIRED)
        {
            *reader_fence_locked_out =
                ii42_am_acquire_convergent_reader_fence(
                    index_relation,
                    root,
                    &snapshot->manifest,
                    reuse_arena
                );
            if (!*reader_fence_locked_out)
            {
                goto accelerator_done;
            }
            if (write_outcome ==
                II42_SEGMENT_COW_WRITE_READER_FENCE_REQUIRED)
            {
                write_outcome =
                    ii42_segment_pages_write_semantic_accelerator_complete_stream_fork(
                        index_relation,
                        MAIN_FORKNUM,
                        root,
                        &snapshot->manifest,
                        source.selected_count,
                        ii42_am_accelerator_produce_term,
                        &source,
                        source.forward_chunk_count,
                        source.document_shift,
                        ii42_am_accelerator_produce_forward,
                        &source,
                        reuse_arena,
                        next_manifest,
                        result_out
                    );
            }
            else
            {
                write_outcome = II42_SEGMENT_COW_WRITE_WRITTEN;
            }
        }
        if (write_outcome != II42_SEGMENT_COW_WRITE_WRITTEN)
        {
            ereport(
                ERROR,
                (errmsg("ii42 accelerator reader-fenced publication failed"))
            );
        }
        prepared = true;

accelerator_done:
        ;
    }
    PG_FINALLY();
    {
        ii42_am_accelerator_source_free(&source);
    }
    PG_END_TRY();
    return prepared;
}
