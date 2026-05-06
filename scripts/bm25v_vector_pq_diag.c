#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BM25V_SEGMENT_MAGIC "BM25VSG1"
#define BM25V_SEGMENT_HEADER_BYTES 128U
#define BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA 4U
#define BM25V_SHARD_FOREST_MAGIC "BM25VF1"
#define BM25V_SHARD_FOREST_HEADER_BYTES 96U
#define BM25V_SHARD_FOREST_RECORD_BYTES 56U
#define BM25V_SECTION_DIRECTORY_MAGIC "BM25VD1"
#define BM25V_SECTION_DIRECTORY_HEADER_BYTES 64U
#define BM25V_SECTION_DIRECTORY_RECORD_BYTES 32U
#define BM25V_VECTOR_PQ_MAGIC "BM25VP1"
#define BM25V_VECTOR_PQ_HEADER_BYTES 112U

typedef struct bm25v_segment_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t levels;
    uint32_t dimensions;
    uint32_t code_bytes_per_record;
    uint32_t full_vector_bytes_per_record;
    uint32_t block_size;
    uint64_t generation_id;
    uint64_t base_records;
    uint64_t mins_offset;
    uint64_t steps_offset;
    uint64_t errors_offset;
    uint64_t doc_ids_offset;
    uint64_t codes_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_segment_header;

typedef struct bm25v_shard_forest_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t shard_record_bytes;
    uint32_t shard_count;
    uint64_t base_records;
    uint64_t shard_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t hivf_blobs_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_shard_forest_header;

typedef struct bm25v_section_directory_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t section_record_bytes;
    uint32_t section_count;
    uint64_t section_records_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_section_directory_header;

typedef struct bm25v_section_directory_record
{
    char tag[8];
    uint64_t section_offset;
    uint64_t section_bytes;
    uint64_t flags;
} bm25v_section_directory_record;

typedef struct bm25v_vector_pq_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t dimensions;
    uint32_t subvector_count;
    uint32_t centroid_count;
    uint32_t code_dtype_bytes;
    uint32_t metric;
    uint32_t reserved32;
    uint64_t row_count;
    uint64_t codebook_offset;
    uint64_t codebook_bytes;
    uint64_t codes_offset;
    uint64_t codes_bytes;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_vector_pq_header;

typedef struct bm25v_hit
{
    uint64_t row;
    uint64_t doc_id;
    float distance;
} bm25v_hit;

typedef struct bm25v_u64_list
{
    uint64_t *items;
    size_t count;
    size_t capacity;
} bm25v_u64_list;

_Static_assert(
    sizeof(bm25v_segment_header) == BM25V_SEGMENT_HEADER_BYTES,
    "BM25v segment header must stay 128 bytes"
);
_Static_assert(
    sizeof(bm25v_shard_forest_header) == BM25V_SHARD_FOREST_HEADER_BYTES,
    "BM25v shard forest header must stay 96 bytes"
);
_Static_assert(
    sizeof(bm25v_section_directory_header) ==
        BM25V_SECTION_DIRECTORY_HEADER_BYTES,
    "BM25v section directory header must stay 64 bytes"
);
_Static_assert(
    sizeof(bm25v_section_directory_record) ==
        BM25V_SECTION_DIRECTORY_RECORD_BYTES,
    "BM25v section directory record must stay 32 bytes"
);
_Static_assert(
    sizeof(bm25v_vector_pq_header) == BM25V_VECTOR_PQ_HEADER_BYTES,
    "BM25v vector PQ header must stay 112 bytes"
);

static bool
range_valid(size_t file_size, uint64_t offset, uint64_t length)
{
    return offset <= file_size && length <= file_size - offset;
}

static uint64_t
read_u64_reserved(const unsigned char *reserved, size_t offset)
{
    uint64_t value = 0;
    memcpy(&value, reserved + offset, sizeof(value));
    return value;
}

static uint8_t *
read_entire_file(const char *path, size_t *size_out)
{
    FILE *file = fopen(path, "rb");
    uint8_t *data;
    long size;

    if (file == NULL)
    {
        fprintf(stderr, "failed to open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0)
    {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    size = ftell(file);
    if (size < 0)
    {
        fprintf(stderr, "failed to size %s\n", path);
        exit(2);
    }
    rewind(file);
    data = malloc((size_t) size);
    if (data == NULL)
    {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    if (fread(data, 1, (size_t) size, file) != (size_t) size)
    {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    *size_out = (size_t) size;
    return data;
}

static float *
parse_query(const char *text, uint32_t dimensions)
{
    float *query = calloc(dimensions, sizeof(*query));
    char *copy = strdup(text);
    char *cursor = copy;
    uint32_t index = 0;

    if (query == NULL || copy == NULL)
    {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    while (cursor != NULL && *cursor != '\0')
    {
        char *next = strchr(cursor, ',');
        char *end = NULL;
        float value;

        if (next != NULL)
        {
            *next = '\0';
            next++;
        }
        if (index >= dimensions)
        {
            fprintf(stderr, "query vector has too many dimensions\n");
            exit(2);
        }
        value = strtof(cursor, &end);
        if (end == cursor || (end != NULL && *end != '\0') || !isfinite(value))
        {
            fprintf(stderr, "query vector contains an invalid value\n");
            exit(2);
        }
        query[index++] = value;
        cursor = next;
    }
    if (index != dimensions)
    {
        fprintf(stderr, "query vector dimension mismatch\n");
        exit(2);
    }
    free(copy);
    return query;
}

static void
u64_list_push(bm25v_u64_list *list, uint64_t value)
{
    if (list->count == list->capacity)
    {
        size_t next_capacity = list->capacity == 0 ? 16 : list->capacity * 2;
        uint64_t *next = realloc(
            list->items,
            next_capacity * sizeof(*list->items)
        );

        if (next == NULL)
        {
            fprintf(stderr, "out of memory\n");
            exit(2);
        }
        list->items = next;
        list->capacity = next_capacity;
    }
    list->items[list->count++] = value;
}

static bm25v_u64_list
parse_u64_list(const char *text)
{
    bm25v_u64_list list = {0};
    char *copy = strdup(text);
    char *cursor = copy;

    if (copy == NULL)
    {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    if (*text == '\0')
    {
        free(copy);
        return list;
    }
    for (;;)
    {
        char *next = strchr(cursor, ',');
        char *end = NULL;
        unsigned long long value;

        if (next != NULL)
        {
            *next = '\0';
            next++;
        }
        errno = 0;
        value = strtoull(cursor, &end, 10);
        if (errno != 0 || end == cursor || *end != '\0')
        {
            fprintf(stderr, "invalid uint64 list item: %s\n", cursor);
            exit(2);
        }
        u64_list_push(&list, (uint64_t) value);
        if (next == NULL)
        {
            break;
        }
        cursor = next;
    }
    free(copy);
    return list;
}

static const bm25v_vector_pq_header *
locate_vector_pq(
    const uint8_t *data,
    size_t file_size,
    const bm25v_segment_header *segment,
    uint64_t *section_offset_out,
    uint64_t *section_bytes_out
)
{
    uint64_t code_bytes = segment->base_records *
        segment->code_bytes_per_record;
    uint64_t codes_end = segment->codes_offset + code_bytes;
    uint64_t block_metadata_offset = read_u64_reserved(segment->reserved, 0);
    uint64_t block_metadata_bytes = read_u64_reserved(segment->reserved, 16);
    uint64_t forest_offset = (
        block_metadata_bytes > 0 ?
        block_metadata_offset + block_metadata_bytes :
        codes_end
    );
    const bm25v_shard_forest_header *forest;
    uint64_t extension_offset;
    uint64_t extension_global;
    uint64_t extension_bytes;

    if ((segment->flags & BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA) == 0)
    {
        fprintf(stderr, "segment has no shard forest metadata\n");
        exit(2);
    }
    if (!range_valid(file_size, forest_offset, sizeof(*forest)))
    {
        fprintf(stderr, "shard forest header is outside segment\n");
        exit(2);
    }
    forest = (const bm25v_shard_forest_header *) (data + forest_offset);
    if (memcmp(forest->magic, BM25V_SHARD_FOREST_MAGIC, 8) != 0 ||
        forest->header_bytes != BM25V_SHARD_FOREST_HEADER_BYTES ||
        forest->shard_record_bytes != BM25V_SHARD_FOREST_RECORD_BYTES)
    {
        fprintf(stderr, "unsupported shard forest metadata\n");
        exit(2);
    }
    extension_offset = read_u64_reserved(forest->reserved, 16);
    if (extension_offset == 0)
    {
        fprintf(stderr, "shard forest has no metadata extension\n");
        exit(2);
    }
    if (!range_valid(file_size, forest_offset, forest->total_bytes) ||
        extension_offset > forest->total_bytes)
    {
        fprintf(stderr, "shard forest extension range is invalid\n");
        exit(2);
    }
    extension_global = forest_offset + extension_offset;
    extension_bytes = forest->total_bytes - extension_offset;
    if (memcmp(data + extension_global, BM25V_VECTOR_PQ_MAGIC, 8) == 0)
    {
        *section_offset_out = extension_global;
        *section_bytes_out = extension_bytes;
        return (const bm25v_vector_pq_header *) (data + extension_global);
    }
    if (memcmp(data + extension_global, BM25V_SECTION_DIRECTORY_MAGIC, 8) == 0)
    {
        const bm25v_section_directory_header *directory =
            (const bm25v_section_directory_header *) (data + extension_global);

        if (directory->header_bytes != BM25V_SECTION_DIRECTORY_HEADER_BYTES ||
            directory->section_record_bytes !=
                BM25V_SECTION_DIRECTORY_RECORD_BYTES)
        {
            fprintf(stderr, "unsupported section directory\n");
            exit(2);
        }
        for (uint32_t index = 0; index < directory->section_count; index++)
        {
            const bm25v_section_directory_record *record;
            uint64_t record_offset = extension_global +
                directory->section_records_offset +
                (uint64_t) index * sizeof(*record);

            if (!range_valid(file_size, record_offset, sizeof(*record)))
            {
                fprintf(stderr, "section directory record is invalid\n");
                exit(2);
            }
            record = (const bm25v_section_directory_record *)
                (data + record_offset);
            if (memcmp(record->tag, BM25V_VECTOR_PQ_MAGIC, 8) == 0)
            {
                uint64_t section_global = forest_offset +
                    record->section_offset;

                if (!range_valid(
                        file_size,
                        section_global,
                        record->section_bytes))
                {
                    fprintf(stderr, "vector PQ section range is invalid\n");
                    exit(2);
                }
                *section_offset_out = section_global;
                *section_bytes_out = record->section_bytes;
                return (const bm25v_vector_pq_header *) (data + section_global);
            }
        }
    }
    fprintf(stderr, "BM25VP1 section not found\n");
    exit(2);
}

static void
validate_vector_pq(
    const bm25v_vector_pq_header *pq,
    uint64_t section_bytes,
    uint64_t base_records
)
{
    uint32_t subvector_width;
    uint64_t codebook_bytes;
    uint64_t codes_bytes;

    if (memcmp(pq->magic, BM25V_VECTOR_PQ_MAGIC, 8) != 0 ||
        pq->version != 1 ||
        pq->header_bytes != BM25V_VECTOR_PQ_HEADER_BYTES ||
        pq->metric != 1)
    {
        fprintf(stderr, "unsupported BM25VP1 header\n");
        exit(2);
    }
    if (pq->row_count != base_records ||
        pq->total_bytes != section_bytes ||
        pq->dimensions == 0 ||
        pq->subvector_count == 0 ||
        pq->dimensions % pq->subvector_count != 0 ||
        pq->centroid_count == 0)
    {
        fprintf(stderr, "invalid BM25VP1 shape\n");
        exit(2);
    }
    if (pq->code_dtype_bytes != 1 &&
        pq->code_dtype_bytes != 2 &&
        pq->code_dtype_bytes != 4)
    {
        fprintf(stderr, "unsupported BM25VP1 code dtype\n");
        exit(2);
    }
    subvector_width = pq->dimensions / pq->subvector_count;
    codebook_bytes = (uint64_t) pq->subvector_count *
        pq->centroid_count * subvector_width * sizeof(float);
    codes_bytes = pq->row_count * pq->subvector_count * pq->code_dtype_bytes;
    if (pq->codebook_offset != BM25V_VECTOR_PQ_HEADER_BYTES ||
        pq->codebook_bytes != codebook_bytes ||
        pq->codes_offset != pq->codebook_offset + codebook_bytes ||
        pq->codes_bytes != codes_bytes ||
        pq->total_bytes != pq->codes_offset + pq->codes_bytes)
    {
        fprintf(stderr, "non-canonical BM25VP1 layout\n");
        exit(2);
    }
}

static uint32_t
read_code(const uint8_t *ptr, uint32_t width)
{
    uint32_t value = 0;

    memcpy(&value, ptr, width);
    return value;
}

static bool
hit_better(const bm25v_hit *left, const bm25v_hit *right)
{
    if (left->distance != right->distance)
    {
        return left->distance < right->distance;
    }
    return left->doc_id < right->doc_id;
}

static int
hit_compare(const void *left_ptr, const void *right_ptr)
{
    const bm25v_hit *left = (const bm25v_hit *) left_ptr;
    const bm25v_hit *right = (const bm25v_hit *) right_ptr;

    if (hit_better(left, right))
    {
        return -1;
    }
    if (hit_better(right, left))
    {
        return 1;
    }
    return 0;
}

static size_t
worst_hit_index(const bm25v_hit *hits, size_t count)
{
    size_t worst = 0;

    for (size_t index = 1; index < count; index++)
    {
        if (hit_better(hits + worst, hits + index))
        {
            worst = index;
        }
    }
    return worst;
}

static void
push_hit(bm25v_hit *hits, size_t *count, size_t capacity, bm25v_hit hit)
{
    if (*count < capacity)
    {
        hits[*count] = hit;
        (*count)++;
        return;
    }
    if (capacity > 0)
    {
        size_t worst = worst_hit_index(hits, *count);

        if (hit_better(&hit, hits + worst))
        {
            hits[worst] = hit;
        }
    }
}

static float
pq_adc_distance(
    const uint8_t *section,
    const bm25v_vector_pq_header *pq,
    const float *query,
    uint64_t row
)
{
    uint32_t subvector_width = pq->dimensions / pq->subvector_count;
    uint64_t row_code_offset = pq->codes_offset +
        row * pq->subvector_count * pq->code_dtype_bytes;
    double squared = 0.0;

    for (uint32_t subspace = 0; subspace < pq->subvector_count; subspace++)
    {
        const uint8_t *code_ptr = section + row_code_offset +
            (uint64_t) subspace * pq->code_dtype_bytes;
        uint32_t code = read_code(code_ptr, pq->code_dtype_bytes);
        const float *centroid;

        if (code >= pq->centroid_count)
        {
            fprintf(stderr, "BM25VP1 code references missing centroid\n");
            exit(2);
        }
        centroid = (const float *) (
            section + pq->codebook_offset +
            (((uint64_t) subspace * pq->centroid_count + code) *
             subvector_width * sizeof(float))
        );
        for (uint32_t dim = 0; dim < subvector_width; dim++)
        {
            uint32_t query_dim = subspace * subvector_width + dim;
            double delta = (double) centroid[dim] - (double) query[query_dim];

            squared += delta * delta;
        }
    }
    return (float) sqrt(squared);
}

int
main(int argc, char **argv)
{
    uint8_t *data;
    float *query;
    bm25v_hit *hits;
    size_t file_size = 0;
    size_t hit_count = 0;
    size_t k;
    const bm25v_segment_header *segment;
    const bm25v_vector_pq_header *pq;
    const uint8_t *pq_section;
    const uint64_t *doc_ids;
    bm25v_u64_list requested_rows = {0};
    uint64_t pq_offset = 0;
    uint64_t pq_bytes = 0;

    if (argc != 4 && argc != 5)
    {
        fprintf(stderr, "usage: %s segment query_csv k [rows_csv]\n", argv[0]);
        return 2;
    }
    k = (size_t) strtoull(argv[3], NULL, 10);
    if (k == 0)
    {
        fprintf(stderr, "k must be positive\n");
        return 2;
    }
    if (argc == 5)
    {
        requested_rows = parse_u64_list(argv[4]);
    }
    data = read_entire_file(argv[1], &file_size);
    if (!range_valid(file_size, 0, sizeof(*segment)))
    {
        fprintf(stderr, "segment file is too small\n");
        return 2;
    }
    segment = (const bm25v_segment_header *) data;
    if (memcmp(segment->magic, BM25V_SEGMENT_MAGIC, 8) != 0 ||
        segment->header_bytes != BM25V_SEGMENT_HEADER_BYTES ||
        segment->total_bytes != file_size)
    {
        fprintf(stderr, "unsupported BM25v segment\n");
        return 2;
    }
    pq = locate_vector_pq(data, file_size, segment, &pq_offset, &pq_bytes);
    validate_vector_pq(pq, pq_bytes, segment->base_records);
    query = parse_query(argv[2], pq->dimensions);
    pq_section = data + pq_offset;
    if (!range_valid(
            file_size,
            segment->doc_ids_offset,
            segment->base_records * sizeof(uint64_t)))
    {
        fprintf(stderr, "doc id range is invalid\n");
        return 2;
    }
    doc_ids = (const uint64_t *) (data + segment->doc_ids_offset);
    hits = calloc(k, sizeof(*hits));
    if (hits == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    for (uint64_t row = 0; row < pq->row_count; row++)
    {
        push_hit(
            hits,
            &hit_count,
            k,
            (bm25v_hit) {
                .row = row,
                .doc_id = doc_ids[row],
                .distance = pq_adc_distance(pq_section, pq, query, row),
            }
        );
    }
    qsort(hits, hit_count, sizeof(*hits), hit_compare);

    printf(
        "{\"generation_id\":%llu,\"row_count\":%llu,"
        "\"dimensions\":%u,\"subvector_count\":%u,\"hits\":[",
        (unsigned long long) segment->generation_id,
        (unsigned long long) pq->row_count,
        pq->dimensions,
        pq->subvector_count
    );
    for (size_t index = 0; index < hit_count; index++)
    {
        printf(
            "%s{\"row\":%llu,\"doc_id\":%llu,\"distance\":%.9g}",
            index == 0 ? "" : ",",
            (unsigned long long) hits[index].row,
            (unsigned long long) hits[index].doc_id,
            (double) hits[index].distance
        );
    }
    printf("]");
    if (requested_rows.count > 0)
    {
        printf(",\"row_distances\":[");
        for (size_t index = 0; index < requested_rows.count; index++)
        {
            uint64_t row = requested_rows.items[index];

            if (row >= pq->row_count)
            {
                fprintf(stderr, "requested row is outside BM25VP1\n");
                return 2;
            }
            printf(
                "%s{\"row\":%llu,\"doc_id\":%llu,\"distance\":%.9g}",
                index == 0 ? "" : ",",
                (unsigned long long) row,
                (unsigned long long) doc_ids[row],
                (double) pq_adc_distance(pq_section, pq, query, row)
            );
        }
        printf("]");
    }
    printf("}\n");
    free(hits);
    free(requested_rows.items);
    free(query);
    free(data);
    return 0;
}
