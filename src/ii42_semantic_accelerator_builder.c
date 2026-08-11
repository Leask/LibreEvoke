#include "ii42_semantic_accelerator_builder.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

typedef struct ii42_accelerator_builder_pair
{
    uint32_t term_id;
    float impact;
} ii42_accelerator_builder_pair;

typedef struct ii42_accelerator_builder_seed
{
    uint64_t key;
    uint32_t document_index;
    uint32_t document_id;
} ii42_accelerator_builder_seed;

typedef struct ii42_accelerator_builder_frequency
{
    uint32_t term_id;
    uint32_t document_frequency;
} ii42_accelerator_builder_frequency;

static int
ii42_accelerator_builder_compare_u32(const void *left, const void *right)
{
    const uint32_t a = *(const uint32_t *) left;
    const uint32_t b = *(const uint32_t *) right;

    return a < b ? -1 : a > b ? 1 : 0;
}

static int
ii42_accelerator_builder_compare_term(const void *left, const void *right)
{
    const ii42_accelerator_builder_pair *a = left;
    const ii42_accelerator_builder_pair *b = right;

    return a->term_id < b->term_id
        ? -1
        : a->term_id > b->term_id ? 1 : 0;
}

static int
ii42_accelerator_builder_compare_impact(const void *left, const void *right)
{
    const ii42_accelerator_builder_pair *a = left;
    const ii42_accelerator_builder_pair *b = right;

    if (a->impact > b->impact)
    {
        return -1;
    }
    if (a->impact < b->impact)
    {
        return 1;
    }
    return a->term_id < b->term_id
        ? -1
        : a->term_id > b->term_id ? 1 : 0;
}

static int
ii42_accelerator_builder_compare_seed(const void *left, const void *right)
{
    const ii42_accelerator_builder_seed *a = left;
    const ii42_accelerator_builder_seed *b = right;

    if (a->key < b->key)
    {
        return -1;
    }
    if (a->key > b->key)
    {
        return 1;
    }
    return a->document_id < b->document_id
        ? -1
        : a->document_id > b->document_id ? 1 : 0;
}

static int
ii42_accelerator_builder_compare_frequency(
    const void *left,
    const void *right
)
{
    const ii42_accelerator_builder_frequency *a = left;
    const ii42_accelerator_builder_frequency *b = right;

    if (a->document_frequency > b->document_frequency)
    {
        return -1;
    }
    if (a->document_frequency < b->document_frequency)
    {
        return 1;
    }
    return a->term_id < b->term_id
        ? -1
        : a->term_id > b->term_id ? 1 : 0;
}

static uint64_t
ii42_accelerator_builder_mix64(uint64_t value)
{
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31U);
}

static ii42_status
ii42_accelerator_builder_validate_view(
    const ii42_semantic_accelerator_document_view *view
)
{
    if (view == NULL || view->term_count == 0 ||
        view->term_ids == NULL || view->impacts == NULL)
    {
        return II42_ERR_INVALID;
    }
    for (uint32_t index = 0; index < view->term_count; index++)
    {
        if (!isfinite(view->impacts[index]) || view->impacts[index] <= 0.0f ||
            (index > 0 && view->term_ids[index - 1U] >= view->term_ids[index]))
        {
            return II42_ERR_FORMAT;
        }
    }
    return II42_OK;
}

static float
ii42_accelerator_builder_dot(
    const uint32_t *left_ids,
    const float *left_impacts,
    uint32_t left_count,
    const uint32_t *right_ids,
    const float *right_impacts,
    uint32_t right_count
)
{
    uint32_t left = 0;
    uint32_t right = 0;
    double score = 0.0;

    while (left < left_count && right < right_count)
    {
        if (left_ids[left] < right_ids[right])
        {
            left++;
        }
        else if (left_ids[left] > right_ids[right])
        {
            right++;
        }
        else
        {
            score += (double) left_impacts[left] * right_impacts[right];
            left++;
            right++;
        }
    }
    return (float) score;
}

static ii42_status
ii42_accelerator_builder_reserve_pairs(
    ii42_accelerator_builder_pair **pairs,
    size_t *capacity,
    size_t required
)
{
    size_t next_capacity;
    ii42_accelerator_builder_pair *next;

    if (required <= *capacity)
    {
        return II42_OK;
    }
    next_capacity = *capacity == 0 ? 64U : *capacity;
    while (next_capacity < required)
    {
        if (next_capacity > SIZE_MAX / 2U)
        {
            return II42_ERR_RANGE;
        }
        next_capacity *= 2U;
    }
    if (next_capacity > SIZE_MAX / sizeof(*next))
    {
        return II42_ERR_RANGE;
    }
    next = realloc(*pairs, next_capacity * sizeof(*next));
    if (next == NULL)
    {
        return II42_ERR_NOMEM;
    }
    *pairs = next;
    *capacity = next_capacity;
    return II42_OK;
}

static bool
ii42_accelerator_builder_multiply_size(
    size_t left,
    size_t right,
    size_t *result_out
)
{
    if (result_out == NULL || (left > 0 && right > SIZE_MAX / left))
    {
        return false;
    }
    *result_out = left * right;
    return true;
}

static ii42_status
ii42_accelerator_builder_append_summaries(
    ii42_semantic_accelerator_summary_input **summaries,
    size_t *count,
    size_t *capacity,
    const ii42_accelerator_builder_pair *pairs,
    size_t pair_count
)
{
    size_t required;
    size_t next_capacity;
    ii42_semantic_accelerator_summary_input *next;

    if (pair_count > SIZE_MAX - *count)
    {
        return II42_ERR_RANGE;
    }
    required = *count + pair_count;
    if (required > UINT32_MAX)
    {
        return II42_ERR_RANGE;
    }
    if (required > *capacity)
    {
        next_capacity = *capacity == 0 ? 64U : *capacity;
        while (next_capacity < required)
        {
            if (next_capacity > SIZE_MAX / 2U)
            {
                return II42_ERR_RANGE;
            }
            next_capacity *= 2U;
        }
        if (next_capacity > SIZE_MAX / sizeof(*next))
        {
            return II42_ERR_RANGE;
        }
        next = realloc(*summaries, next_capacity * sizeof(*next));
        if (next == NULL)
        {
            return II42_ERR_NOMEM;
        }
        *summaries = next;
        *capacity = next_capacity;
    }
    for (size_t index = 0; index < pair_count; index++)
    {
        (*summaries)[*count + index].term_id = pairs[index].term_id;
        (*summaries)[*count + index].max_impact = pairs[index].impact;
    }
    *count = required;
    return II42_OK;
}

void
ii42_semantic_accelerator_owned_term_init(
    ii42_semantic_accelerator_owned_term *term
)
{
    if (term != NULL)
    {
        memset(term, 0, sizeof(*term));
    }
}

void
ii42_semantic_accelerator_owned_term_free(
    ii42_semantic_accelerator_owned_term *term
)
{
    if (term == NULL)
    {
        return;
    }
    free(term->clusters);
    free(term->document_ids);
    free(term->summaries);
    ii42_semantic_accelerator_owned_term_init(term);
}

ii42_status
ii42_semantic_accelerator_select_terms(
    const uint32_t *document_frequencies,
    uint32_t term_count,
    float target_posting_mass,
    uint32_t **term_ids_out,
    uint32_t *selected_count_out,
    float *actual_posting_mass_out
)
{
    ii42_accelerator_builder_frequency *frequencies = NULL;
    uint32_t *selected = NULL;
    uint64_t total = 0;
    uint64_t retained = 0;
    uint32_t nonempty_count = 0;
    uint32_t selected_count = 0;

    if ((term_count > 0 && document_frequencies == NULL) ||
        term_ids_out == NULL || selected_count_out == NULL ||
        actual_posting_mass_out == NULL ||
        !isfinite(target_posting_mass) || target_posting_mass <= 0.0f ||
        target_posting_mass > 1.0f)
    {
        return II42_ERR_INVALID;
    }
    *term_ids_out = NULL;
    *selected_count_out = 0;
    *actual_posting_mass_out = 1.0f;
    for (uint32_t term_id = 0; term_id < term_count; term_id++)
    {
        if (UINT64_MAX - total < document_frequencies[term_id])
        {
            return II42_ERR_RANGE;
        }
        total += document_frequencies[term_id];
        nonempty_count += document_frequencies[term_id] > 0;
    }
    if (total == 0)
    {
        return II42_OK;
    }
    frequencies = malloc(
        (size_t) nonempty_count * sizeof(*frequencies)
    );
    selected = malloc((size_t) nonempty_count * sizeof(*selected));
    if (frequencies == NULL || selected == NULL)
    {
        free(frequencies);
        free(selected);
        return II42_ERR_NOMEM;
    }
    nonempty_count = 0;
    for (uint32_t term_id = 0; term_id < term_count; term_id++)
    {
        if (document_frequencies[term_id] == 0)
        {
            continue;
        }
        frequencies[nonempty_count].term_id = term_id;
        frequencies[nonempty_count].document_frequency =
            document_frequencies[term_id];
        nonempty_count++;
    }
    qsort(
        frequencies,
        nonempty_count,
        sizeof(*frequencies),
        ii42_accelerator_builder_compare_frequency
    );
    while (selected_count < nonempty_count &&
        (selected_count == 0 ||
         (double) retained / total < target_posting_mass))
    {
        retained += frequencies[selected_count].document_frequency;
        selected[selected_count] = frequencies[selected_count].term_id;
        selected_count++;
    }
    qsort(
        selected,
        selected_count,
        sizeof(*selected),
        ii42_accelerator_builder_compare_u32
    );
    free(frequencies);
    *term_ids_out = selected;
    *selected_count_out = selected_count;
    *actual_posting_mass_out = (float) ((double) retained / total);
    return II42_OK;
}

ii42_status
ii42_semantic_accelerator_build_term(
    uint32_t term_id,
    const uint32_t *document_ids,
    uint32_t document_count,
    const ii42_semantic_accelerator_builder_options *options,
    ii42_semantic_accelerator_document_cb read_document,
    void *document_context,
    ii42_semantic_accelerator_owned_term *term_out
)
{
    uint32_t *sorted_documents = NULL;
    uint32_t *top_ids = NULL;
    float *top_impacts = NULL;
    uint32_t *top_counts = NULL;
    ii42_accelerator_builder_seed *seeds = NULL;
    uint32_t *centroid_documents = NULL;
    uint32_t *assignments = NULL;
    uint32_t *cluster_sizes = NULL;
    uint32_t *survivors = NULL;
    uint32_t *survivor_map = NULL;
    uint32_t *cluster_offsets = NULL;
    uint32_t *cluster_cursors = NULL;
    uint32_t *summary_offsets = NULL;
    uint32_t *summary_counts = NULL;
    ii42_accelerator_builder_pair *pair_scratch = NULL;
    size_t pair_capacity = 0;
    ii42_semantic_accelerator_summary_input *summaries = NULL;
    size_t summary_count = 0;
    size_t summary_capacity = 0;
    ii42_semantic_accelerator_owned_term result;
    uint32_t initial_cluster_count;
    uint32_t survivor_count = 0;
    size_t document_bytes;
    size_t top_slots;
    size_t top_id_bytes;
    size_t top_impact_bytes;
    ii42_status status = II42_OK;

    ii42_semantic_accelerator_owned_term_init(&result);
    if (document_ids == NULL || document_count == 0 || options == NULL ||
        read_document == NULL || term_out == NULL ||
        !isfinite(options->centroid_fraction) ||
        options->centroid_fraction <= 0.0f ||
        options->centroid_fraction > 1.0f || options->document_cut == 0 ||
        !isfinite(options->summary_energy) ||
        options->summary_energy <= 0.0f || options->summary_energy > 1.0f)
    {
        return II42_ERR_INVALID;
    }
    if (!ii42_accelerator_builder_multiply_size(
            document_count,
            sizeof(*sorted_documents),
            &document_bytes
        ) ||
        !ii42_accelerator_builder_multiply_size(
            document_count,
            options->document_cut,
            &top_slots
        ) ||
        !ii42_accelerator_builder_multiply_size(
            top_slots,
            sizeof(*top_ids),
            &top_id_bytes
        ) ||
        !ii42_accelerator_builder_multiply_size(
            top_slots,
            sizeof(*top_impacts),
            &top_impact_bytes
        ))
    {
        return II42_ERR_RANGE;
    }
    sorted_documents = malloc(document_bytes);
    top_ids = malloc(top_id_bytes);
    top_impacts = malloc(top_impact_bytes);
    top_counts = calloc(document_count, sizeof(*top_counts));
    seeds = malloc((size_t) document_count * sizeof(*seeds));
    assignments = malloc((size_t) document_count * sizeof(*assignments));
    if (sorted_documents == NULL || top_ids == NULL || top_impacts == NULL ||
        top_counts == NULL || seeds == NULL || assignments == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    memcpy(
        sorted_documents,
        document_ids,
        (size_t) document_count * sizeof(*sorted_documents)
    );
    qsort(
        sorted_documents,
        document_count,
        sizeof(*sorted_documents),
        ii42_accelerator_builder_compare_u32
    );
    for (uint32_t document_index = 0;
         document_index < document_count;
         document_index++)
    {
        ii42_semantic_accelerator_document_view view;
        uint32_t retained_count;

        if (document_index > 0 &&
            sorted_documents[document_index - 1U] ==
                sorted_documents[document_index])
        {
            status = II42_ERR_INVALID;
            goto cleanup;
        }
        memset(&view, 0, sizeof(view));
        status = read_document(
            document_context,
            sorted_documents[document_index],
            &view
        );
        if (status != II42_OK)
        {
            goto cleanup;
        }
        status = ii42_accelerator_builder_validate_view(&view);
        if (status != II42_OK)
        {
            goto cleanup;
        }
        status = ii42_accelerator_builder_reserve_pairs(
            &pair_scratch,
            &pair_capacity,
            view.term_count
        );
        if (status != II42_OK)
        {
            goto cleanup;
        }
        for (uint32_t item = 0; item < view.term_count; item++)
        {
            pair_scratch[item].term_id = view.term_ids[item];
            pair_scratch[item].impact = view.impacts[item];
        }
        qsort(
            pair_scratch,
            view.term_count,
            sizeof(*pair_scratch),
            ii42_accelerator_builder_compare_impact
        );
        retained_count = view.term_count < options->document_cut
            ? view.term_count
            : options->document_cut;
        qsort(
            pair_scratch,
            retained_count,
            sizeof(*pair_scratch),
            ii42_accelerator_builder_compare_term
        );
        top_counts[document_index] = retained_count;
        for (uint32_t item = 0; item < retained_count; item++)
        {
            size_t offset =
                (size_t) document_index * options->document_cut + item;

            top_ids[offset] = pair_scratch[item].term_id;
            top_impacts[offset] = pair_scratch[item].impact;
        }
        seeds[document_index].document_index = document_index;
        seeds[document_index].document_id = sorted_documents[document_index];
        seeds[document_index].key = ii42_accelerator_builder_mix64(
            ((uint64_t) options->random_seed << 32U) ^
            ((uint64_t) term_id << 1U) ^ sorted_documents[document_index]
        );
    }
    initial_cluster_count = (uint32_t) floorf(
        options->centroid_fraction * document_count
    );
    if (initial_cluster_count == 0)
    {
        initial_cluster_count = 1;
    }
    if (initial_cluster_count > document_count)
    {
        initial_cluster_count = document_count;
    }
    qsort(
        seeds,
        document_count,
        sizeof(*seeds),
        ii42_accelerator_builder_compare_seed
    );
    centroid_documents = malloc(
        (size_t) initial_cluster_count * sizeof(*centroid_documents)
    );
    cluster_sizes = calloc(initial_cluster_count, sizeof(*cluster_sizes));
    survivors = malloc(
        (size_t) initial_cluster_count * sizeof(*survivors)
    );
    survivor_map = malloc(
        (size_t) initial_cluster_count * sizeof(*survivor_map)
    );
    if (centroid_documents == NULL || cluster_sizes == NULL ||
        survivors == NULL || survivor_map == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32_t cluster = 0; cluster < initial_cluster_count; cluster++)
    {
        centroid_documents[cluster] = seeds[cluster].document_index;
        survivor_map[cluster] = UINT32_MAX;
    }
    for (uint32_t document_index = 0;
         document_index < document_count;
         document_index++)
    {
        uint32_t best_cluster = 0;
        float best_score = -1.0f;
        size_t document_offset =
            (size_t) document_index * options->document_cut;

        for (uint32_t cluster = 0;
             cluster < initial_cluster_count;
             cluster++)
        {
            uint32_t centroid = centroid_documents[cluster];
            size_t centroid_offset =
                (size_t) centroid * options->document_cut;
            float score = ii42_accelerator_builder_dot(
                &top_ids[document_offset],
                &top_impacts[document_offset],
                top_counts[document_index],
                &top_ids[centroid_offset],
                &top_impacts[centroid_offset],
                top_counts[centroid]
            );

            if (score > best_score)
            {
                best_score = score;
                best_cluster = cluster;
            }
        }
        assignments[document_index] = best_cluster;
        cluster_sizes[best_cluster]++;
    }
    for (uint32_t cluster = 0; cluster < initial_cluster_count; cluster++)
    {
        if (cluster_sizes[cluster] > options->minimum_cluster_size)
        {
            survivor_map[cluster] = survivor_count;
            survivors[survivor_count++] = cluster;
        }
    }
    if (survivor_count == 0)
    {
        uint32_t largest = 0;

        for (uint32_t cluster = 1;
             cluster < initial_cluster_count;
             cluster++)
        {
            if (cluster_sizes[cluster] > cluster_sizes[largest])
            {
                largest = cluster;
            }
        }
        survivor_map[largest] = 0;
        survivors[0] = largest;
        survivor_count = 1;
    }
    memset(cluster_sizes, 0, (size_t) survivor_count * sizeof(*cluster_sizes));
    for (uint32_t document_index = 0;
         document_index < document_count;
         document_index++)
    {
        uint32_t original_cluster = assignments[document_index];
        uint32_t output_cluster = survivor_map[original_cluster];

        if (output_cluster == UINT32_MAX)
        {
            float best_score = -1.0f;
            size_t document_offset =
                (size_t) document_index * options->document_cut;

            output_cluster = 0;
            for (uint32_t candidate = 0;
                 candidate < survivor_count;
                 candidate++)
            {
                uint32_t centroid = centroid_documents[survivors[candidate]];
                size_t centroid_offset =
                    (size_t) centroid * options->document_cut;
                float score = ii42_accelerator_builder_dot(
                    &top_ids[document_offset],
                    &top_impacts[document_offset],
                    top_counts[document_index],
                    &top_ids[centroid_offset],
                    &top_impacts[centroid_offset],
                    top_counts[centroid]
                );

                if (score > best_score)
                {
                    best_score = score;
                    output_cluster = candidate;
                }
            }
        }
        assignments[document_index] = output_cluster;
        cluster_sizes[output_cluster]++;
    }
    result.clusters = calloc(survivor_count, sizeof(*result.clusters));
    result.document_ids = malloc(
        (size_t) document_count * sizeof(*result.document_ids)
    );
    cluster_offsets = calloc(survivor_count + 1U, sizeof(*cluster_offsets));
    cluster_cursors = calloc(survivor_count, sizeof(*cluster_cursors));
    summary_offsets = calloc(survivor_count, sizeof(*summary_offsets));
    summary_counts = calloc(survivor_count, sizeof(*summary_counts));
    if (result.clusters == NULL || result.document_ids == NULL ||
        cluster_offsets == NULL || cluster_cursors == NULL ||
        summary_offsets == NULL || summary_counts == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32_t cluster = 0; cluster < survivor_count; cluster++)
    {
        cluster_offsets[cluster + 1U] =
            cluster_offsets[cluster] + cluster_sizes[cluster];
        cluster_cursors[cluster] = cluster_offsets[cluster];
    }
    for (uint32_t document_index = 0;
         document_index < document_count;
         document_index++)
    {
        uint32_t cluster = assignments[document_index];

        result.document_ids[cluster_cursors[cluster]++] =
            sorted_documents[document_index];
    }
    for (uint32_t cluster = 0; cluster < survivor_count; cluster++)
    {
        size_t pair_count = 0;
        size_t distinct_count = 0;
        double total = 0.0;
        double retained = 0.0;
        size_t retained_count = 0;

        for (uint32_t position = cluster_offsets[cluster];
             position < cluster_offsets[cluster + 1U];
             position++)
        {
            ii42_semantic_accelerator_document_view view;

            memset(&view, 0, sizeof(view));
            status = read_document(
                document_context,
                result.document_ids[position],
                &view
            );
            if (status != II42_OK)
            {
                goto cleanup;
            }
            status = ii42_accelerator_builder_validate_view(&view);
            if (status != II42_OK)
            {
                goto cleanup;
            }
            if (view.term_count > SIZE_MAX - pair_count)
            {
                status = II42_ERR_RANGE;
                goto cleanup;
            }
            status = ii42_accelerator_builder_reserve_pairs(
                &pair_scratch,
                &pair_capacity,
                pair_count + view.term_count
            );
            if (status != II42_OK)
            {
                goto cleanup;
            }
            for (uint32_t item = 0; item < view.term_count; item++)
            {
                pair_scratch[pair_count + item].term_id =
                    view.term_ids[item];
                pair_scratch[pair_count + item].impact = view.impacts[item];
            }
            pair_count += view.term_count;
        }
        qsort(
            pair_scratch,
            pair_count,
            sizeof(*pair_scratch),
            ii42_accelerator_builder_compare_term
        );
        for (size_t item = 0; item < pair_count; item++)
        {
            if (distinct_count == 0 ||
                pair_scratch[distinct_count - 1U].term_id !=
                    pair_scratch[item].term_id)
            {
                pair_scratch[distinct_count++] = pair_scratch[item];
            }
            else if (pair_scratch[item].impact >
                pair_scratch[distinct_count - 1U].impact)
            {
                pair_scratch[distinct_count - 1U].impact =
                    pair_scratch[item].impact;
            }
        }
        qsort(
            pair_scratch,
            distinct_count,
            sizeof(*pair_scratch),
            ii42_accelerator_builder_compare_impact
        );
        for (size_t item = 0; item < distinct_count; item++)
        {
            total += pair_scratch[item].impact;
        }
        while (retained_count < distinct_count &&
            (retained_count == 0 ||
             retained < options->summary_energy * total))
        {
            retained += pair_scratch[retained_count].impact;
            retained_count++;
        }
        if (retained_count > UINT16_MAX)
        {
            status = II42_ERR_RANGE;
            goto cleanup;
        }
        qsort(
            pair_scratch,
            retained_count,
            sizeof(*pair_scratch),
            ii42_accelerator_builder_compare_term
        );
        summary_offsets[cluster] = (uint32_t) summary_count;
        summary_counts[cluster] = (uint32_t) retained_count;
        status = ii42_accelerator_builder_append_summaries(
            &summaries,
            &summary_count,
            &summary_capacity,
            pair_scratch,
            retained_count
        );
        if (status != II42_OK)
        {
            goto cleanup;
        }
    }
    result.summaries = summaries;
    summaries = NULL;
    for (uint32_t cluster = 0; cluster < survivor_count; cluster++)
    {
        result.clusters[cluster].document_ids =
            &result.document_ids[cluster_offsets[cluster]];
        result.clusters[cluster].document_count = cluster_sizes[cluster];
        result.clusters[cluster].summary =
            &result.summaries[summary_offsets[cluster]];
        result.clusters[cluster].summary_count = summary_counts[cluster];
    }
    result.input.term_id = term_id;
    result.input.clusters = result.clusters;
    result.input.cluster_count = survivor_count;
    ii42_semantic_accelerator_owned_term_free(term_out);
    *term_out = result;
    ii42_semantic_accelerator_owned_term_init(&result);

cleanup:
    free(sorted_documents);
    free(top_ids);
    free(top_impacts);
    free(top_counts);
    free(seeds);
    free(centroid_documents);
    free(assignments);
    free(cluster_sizes);
    free(survivors);
    free(survivor_map);
    free(cluster_offsets);
    free(cluster_cursors);
    free(summary_offsets);
    free(summary_counts);
    free(pair_scratch);
    free(summaries);
    ii42_semantic_accelerator_owned_term_free(&result);
    return status;
}
