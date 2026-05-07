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
#define BM25V_SECTION_DIRECTORY_MAGIC "BM25VD1"
#define BM25V_SECTION_DIRECTORY_HEADER_BYTES 64U
#define BM25V_SECTION_DIRECTORY_RECORD_BYTES 32U
#define BM25V_TAIL_VECTOR_UPPER_MAGIC "BM25VU2"
#define BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES 92U
#define BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES 16U
#define BM25V_TAIL_VECTOR_UPPER_ROW_VALID 1U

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

typedef struct bm25v_bytes
{
    const uint8_t *data;
    size_t size;
} bm25v_bytes;

typedef struct bm25v_u64_list
{
    uint64_t *items;
    size_t count;
    size_t capacity;
} bm25v_u64_list;

typedef struct bm25v_f32_list
{
    float *items;
    size_t count;
} bm25v_f32_list;

typedef struct bm25v_tail_vector_upper_header
{
    uint32_t version;
    uint32_t header_bytes;
    uint32_t row_record_bytes;
    uint32_t row_header_bytes;
    uint32_t code_bytes_per_record;
    uint32_t dimensions;
    uint32_t reserved32;
    uint64_t row_count;
    uint64_t record_count;
    uint64_t records_offset;
    uint64_t total_bytes;
} bm25v_tail_vector_upper_header;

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

static bool
range_valid(size_t file_size, uint64_t offset, uint64_t length)
{
    return offset <= file_size && length <= file_size - offset;
}

static uint32_t
read_u32_le(const uint8_t *data)
{
    uint32_t value = 0;

    memcpy(&value, data, sizeof(value));
    return value;
}

static uint64_t
read_u64_le(const uint8_t *data)
{
    uint64_t value = 0;

    memcpy(&value, data, sizeof(value));
    return value;
}

static float
read_f32_le(const uint8_t *data)
{
    float value = 0.0f;

    memcpy(&value, data, sizeof(value));
    return value;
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
        fprintf(stderr, "failed to allocate file buffer\n");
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

static void
u64_list_push(bm25v_u64_list *list, uint64_t value)
{
    uint64_t *items;
    size_t capacity;

    if (list->count == list->capacity)
    {
        capacity = list->capacity == 0 ? 8 : list->capacity * 2;
        items = realloc(list->items, capacity * sizeof(uint64_t));
        if (items == NULL)
        {
            fprintf(stderr, "failed to grow row list\n");
            exit(2);
        }
        list->items = items;
        list->capacity = capacity;
    }
    list->items[list->count++] = value;
}

static int
compare_u64(const void *left, const void *right)
{
    uint64_t a = *(const uint64_t *) left;
    uint64_t b = *(const uint64_t *) right;

    return (a > b) - (a < b);
}

static void
sort_unique_u64(bm25v_u64_list *list)
{
    size_t write_index = 0;

    if (list->count == 0)
        return;
    qsort(list->items, list->count, sizeof(uint64_t), compare_u64);
    for (size_t index = 0; index < list->count; index++)
    {
        if (write_index == 0 ||
            list->items[index] != list->items[write_index - 1])
        {
            list->items[write_index++] = list->items[index];
        }
    }
    list->count = write_index;
}

static bm25v_u64_list
parse_row_list(const char *csv, uint64_t row_count)
{
    bm25v_u64_list rows = {0};
    char *copy = malloc(strlen(csv) + 1);
    char *token;

    if (copy == NULL)
    {
        fprintf(stderr, "failed to allocate row csv\n");
        exit(2);
    }
    strcpy(copy, csv);
    token = strtok(copy, ",");
    while (token != NULL)
    {
        char *end = NULL;
        unsigned long long value = strtoull(token, &end, 10);

        if (end == token || *end != '\0' || value >= row_count)
        {
            fprintf(stderr, "invalid requested row: %s\n", token);
            exit(2);
        }
        u64_list_push(&rows, (uint64_t) value);
        token = strtok(NULL, ",");
    }
    free(copy);
    sort_unique_u64(&rows);
    return rows;
}

static bm25v_f32_list
parse_f32_list(const char *csv, uint32_t dimensions)
{
    bm25v_f32_list values = {0};
    char *copy = malloc(strlen(csv) + 1);
    char *token;
    size_t capacity = dimensions == 0 ? 1 : dimensions;

    values.items = calloc(capacity, sizeof(float));
    if (copy == NULL || values.items == NULL)
    {
        fprintf(stderr, "failed to allocate query vector\n");
        exit(2);
    }
    strcpy(copy, csv);
    token = strtok(copy, ",");
    while (token != NULL)
    {
        char *end = NULL;
        float value = strtof(token, &end);

        if (end == token || *end != '\0' || !isfinite(value) ||
            values.count >= dimensions)
        {
            fprintf(stderr, "invalid query vector value: %s\n", token);
            exit(2);
        }
        values.items[values.count++] = value;
        token = strtok(NULL, ",");
    }
    free(copy);
    if (values.count != dimensions)
    {
        fprintf(stderr, "query vector dimension mismatch\n");
        exit(2);
    }
    return values;
}

static bm25v_bytes
find_section(const uint8_t *data, size_t size, const char *tag)
{
    const bm25v_segment_header *segment;
    const bm25v_shard_forest_header *forest;
    uint64_t block_metadata_offset;
    uint64_t block_metadata_bytes;
    uint64_t metadata_offset;
    uint64_t extension_offset;
    const uint8_t *extension;

    if (size < sizeof(*segment))
    {
        fprintf(stderr, "segment is too small\n");
        exit(2);
    }
    segment = (const bm25v_segment_header *) data;
    if (memcmp(segment->magic, BM25V_SEGMENT_MAGIC, 8) != 0 ||
        segment->header_bytes != BM25V_SEGMENT_HEADER_BYTES ||
        segment->total_bytes != size)
    {
        fprintf(stderr, "invalid BM25v segment header\n");
        exit(2);
    }
    if ((segment->flags & BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA) == 0)
    {
        fprintf(stderr, "segment has no shard forest metadata\n");
        exit(2);
    }
    block_metadata_offset = read_u64_reserved(segment->reserved, 0);
    block_metadata_bytes = read_u64_reserved(segment->reserved, 16);
    metadata_offset = (
        block_metadata_bytes > 0 ?
        block_metadata_offset + block_metadata_bytes :
        segment->codes_offset +
            segment->base_records * segment->code_bytes_per_record
    );
    if (!range_valid(size, metadata_offset, sizeof(*forest)))
    {
        fprintf(stderr, "invalid shard forest metadata offset\n");
        exit(2);
    }
    forest = (const bm25v_shard_forest_header *) (data + metadata_offset);
    if (memcmp(forest->magic, BM25V_SHARD_FOREST_MAGIC, 8) != 0 ||
        forest->header_bytes != BM25V_SHARD_FOREST_HEADER_BYTES ||
        forest->base_records != segment->base_records)
    {
        fprintf(stderr, "invalid shard forest metadata header\n");
        exit(2);
    }
    extension_offset = read_u64_reserved(forest->reserved, 16);
    if (extension_offset == 0 ||
        !range_valid(forest->total_bytes, extension_offset, 8))
    {
        fprintf(stderr, "shard forest has no metadata extension\n");
        exit(2);
    }
    extension = data + metadata_offset + extension_offset;
    if (memcmp(extension, tag, 8) == 0)
    {
        return (bm25v_bytes) {
            extension,
            (size_t) (forest->total_bytes - extension_offset),
        };
    }
    if (memcmp(extension, BM25V_SECTION_DIRECTORY_MAGIC, 8) != 0)
    {
        fprintf(stderr, "unsupported metadata extension\n");
        exit(2);
    }

    {
        const bm25v_section_directory_header *directory =
            (const bm25v_section_directory_header *) extension;

        if (directory->header_bytes != BM25V_SECTION_DIRECTORY_HEADER_BYTES ||
            directory->section_record_bytes !=
                BM25V_SECTION_DIRECTORY_RECORD_BYTES)
        {
            fprintf(stderr, "invalid section directory header\n");
            exit(2);
        }
        for (uint32_t index = 0; index < directory->section_count; index++)
        {
            const bm25v_section_directory_record *record =
                (const bm25v_section_directory_record *) (
                    extension + directory->section_records_offset +
                    index * BM25V_SECTION_DIRECTORY_RECORD_BYTES
                );

            if (memcmp(record->tag, tag, 8) == 0)
            {
                if (!range_valid(
                    forest->total_bytes,
                    record->section_offset,
                    record->section_bytes))
                {
                    fprintf(stderr, "invalid BM25VU2 section range\n");
                    exit(2);
                }
                return (bm25v_bytes) {
                    data + metadata_offset + record->section_offset,
                    (size_t) record->section_bytes,
                };
            }
        }
    }
    fprintf(stderr, "BM25VU2 section not found\n");
    exit(2);
}

static bm25v_tail_vector_upper_header
validate_tail_vector_upper_section(
    bm25v_bytes section,
    uint64_t base_records,
    uint32_t dimensions
)
{
    bm25v_tail_vector_upper_header header;
    uint64_t expected_total_bytes;

    if (section.size < BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES)
    {
        fprintf(stderr, "BM25VU2 section is too small\n");
        exit(2);
    }
    if (memcmp(section.data, BM25V_TAIL_VECTOR_UPPER_MAGIC, 8) != 0)
    {
        fprintf(stderr, "invalid BM25VU2 magic\n");
        exit(2);
    }
    header.version = read_u32_le(section.data + 8);
    header.header_bytes = read_u32_le(section.data + 12);
    header.row_record_bytes = read_u32_le(section.data + 16);
    header.row_header_bytes = read_u32_le(section.data + 20);
    header.code_bytes_per_record = read_u32_le(section.data + 24);
    header.dimensions = read_u32_le(section.data + 28);
    header.reserved32 = read_u32_le(section.data + 32);
    header.row_count = read_u64_le(section.data + 36);
    header.record_count = read_u64_le(section.data + 44);
    header.records_offset = read_u64_le(section.data + 52);
    header.total_bytes = read_u64_le(section.data + 60);
    expected_total_bytes = (
        header.records_offset +
        header.record_count * header.row_record_bytes
    );

    if (header.version != 1 ||
        header.header_bytes != BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES ||
        header.row_header_bytes != BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        header.row_record_bytes !=
            header.row_header_bytes + header.code_bytes_per_record ||
        header.code_bytes_per_record != dimensions ||
        header.dimensions != dimensions ||
        header.reserved32 != 0 ||
        header.row_count != base_records ||
        header.record_count != base_records ||
        header.records_offset != BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES ||
        header.total_bytes != section.size ||
        header.total_bytes != expected_total_bytes)
    {
        fprintf(stderr, "unsupported BM25VU2 header\n");
        exit(2);
    }
    if (!range_valid(
        section.size,
        header.records_offset,
        header.record_count * header.row_record_bytes))
    {
        fprintf(stderr, "invalid BM25VU2 record range\n");
        exit(2);
    }
    for (uint64_t row = 0; row < header.record_count; row++)
    {
        const uint8_t *record =
            section.data + header.records_offset +
            row * header.row_record_bytes;
        uint64_t row_id = read_u64_le(record);
        float error = read_f32_le(record + 8);
        uint32_t flags = read_u32_le(record + 12);

        if (row_id != row ||
            flags != BM25V_TAIL_VECTOR_UPPER_ROW_VALID ||
            !isfinite(error) ||
            error < 0.0f)
        {
            fprintf(stderr, "invalid BM25VU2 row\n");
            exit(2);
        }
    }
    return header;
}

static float
l2_code(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    uint32_t dimensions
)
{
    float sum = 0.0f;

    for (uint32_t index = 0; index < dimensions; index++)
    {
        float rebuilt = mins[index] + ((float) code[index] * steps[index]);
        float diff = rebuilt - query[index];

        sum += diff * diff;
    }
    return sqrtf(sum);
}

static float
fixed_vector_norm_l2(float distance)
{
    if (!isfinite(distance))
        return 0.0f;
    if (distance < 0.0f)
        distance = 0.0f;
    return 1.0f / (1.0f + distance);
}

static float *
read_f32_array(const uint8_t *data, uint64_t offset, uint32_t count)
{
    float *values = calloc(count, sizeof(float));

    if (values == NULL)
    {
        fprintf(stderr, "failed to allocate float array\n");
        exit(2);
    }
    for (uint32_t index = 0; index < count; index++)
        values[index] = read_f32_le(data + offset + index * sizeof(float));
    return values;
}

static void
print_summary(
    const bm25v_tail_vector_upper_header *header,
    const uint8_t *section)
{
    float min_error = INFINITY;
    float max_error = 0.0f;

    for (uint64_t row = 0; row < header->record_count; row++)
    {
        const uint8_t *record =
            section + header->records_offset + row * header->row_record_bytes;
        float error = read_f32_le(record + 8);

        if (error < min_error)
            min_error = error;
        if (error > max_error)
            max_error = error;
    }
    if (!isfinite(min_error))
        min_error = 0.0f;
    printf(
        "{\"format\":\"bm25v_tail_vector_upper_input_v1\","
        "\"row_count\":%llu,"
        "\"record_count\":%llu,"
        "\"dimensions\":%u,"
        "\"code_bytes_per_record\":%u,"
        "\"row_record_bytes\":%u,"
        "\"payload_bytes\":%llu,"
        "\"min_error\":%.9g,"
        "\"max_error\":%.9g}\n",
        (unsigned long long) header->row_count,
        (unsigned long long) header->record_count,
        header->dimensions,
        header->code_bytes_per_record,
        header->row_record_bytes,
        (unsigned long long) (
            header->record_count * header->row_record_bytes
        ),
        (double) min_error,
        (double) max_error
    );
}

static void
print_projection(
    const bm25v_segment_header *segment,
    const bm25v_tail_vector_upper_header *header,
    const uint8_t *data,
    const uint8_t *section,
    const char *query_csv,
    const char *row_csv,
    float vector_weight)
{
    bm25v_f32_list query = parse_f32_list(query_csv, segment->dimensions);
    bm25v_u64_list rows = parse_row_list(row_csv, header->row_count);
    float *mins = read_f32_array(data, segment->mins_offset, segment->dimensions);
    float *steps = read_f32_array(
        data,
        segment->steps_offset,
        segment->dimensions
    );

    printf(
        "{\"projection\":{\"requested_row_count\":%zu,"
        "\"record_count\":%zu,"
        "\"row_record_bytes\":%u,"
        "\"projection_payload_bytes\":%llu,"
        "\"rows\":[",
        rows.count,
        rows.count,
        header->row_record_bytes,
        (unsigned long long) (rows.count * header->row_record_bytes)
    );
    for (size_t index = 0; index < rows.count; index++)
    {
        uint64_t row_id = rows.items[index];
        const uint8_t *record =
            section + header->records_offset +
            row_id * header->row_record_bytes;
        uint64_t stored_row_id = read_u64_le(record);
        float error = read_f32_le(record + 8);
        uint32_t flags = read_u32_le(record + 12);
        const uint8_t *code = record + header->row_header_bytes;
        float approx;
        float lower;
        float vector_upper;

        if (stored_row_id != row_id ||
            flags != BM25V_TAIL_VECTOR_UPPER_ROW_VALID)
        {
            fprintf(stderr, "requested BM25VU2 row is invalid\n");
            exit(2);
        }
        approx = l2_code(code, mins, steps, query.items, segment->dimensions);
        lower = approx - error;
        if (lower < 0.0f)
            lower = 0.0f;
        vector_upper = vector_weight * fixed_vector_norm_l2(lower);
        if (index > 0)
            putchar(',');
        printf(
            "{\"row_id\":%llu,\"error\":%.9g,"
            "\"approx_l2\":%.9g,\"lower_l2\":%.9g,"
            "\"vector_upper\":%.9g}",
            (unsigned long long) row_id,
            (double) error,
            (double) approx,
            (double) lower,
            (double) vector_upper
        );
    }
    printf("]}}\n");
    free(mins);
    free(steps);
    free(query.items);
    free(rows.items);
}

int
main(int argc, char **argv)
{
    uint8_t *data;
    size_t size = 0;
    const bm25v_segment_header *segment;
    bm25v_bytes section;
    bm25v_tail_vector_upper_header upper;
    float vector_weight = 1.0f;

    if (argc != 2 && argc != 4 && argc != 5)
    {
        fprintf(
            stderr,
            "usage: %s SEGMENT [QUERY_CSV ROW_CSV [VECTOR_WEIGHT]]\n",
            argv[0]
        );
        return 2;
    }
    data = read_entire_file(argv[1], &size);
    segment = (const bm25v_segment_header *) data;
    section = find_section(data, size, BM25V_TAIL_VECTOR_UPPER_MAGIC);
    upper = validate_tail_vector_upper_section(
        section,
        segment->base_records,
        segment->dimensions
    );
    if (argc == 2)
    {
        print_summary(&upper, section.data);
    }
    else
    {
        if (argc == 5)
        {
            char *end = NULL;

            vector_weight = strtof(argv[4], &end);
            if (end == argv[4] || *end != '\0' || !isfinite(vector_weight))
            {
                fprintf(stderr, "invalid vector weight\n");
                return 2;
            }
        }
        print_projection(
            segment,
            &upper,
            data,
            section.data,
            argv[2],
            argv[3],
            vector_weight
        );
    }
    free(data);
    return 0;
}
