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
#define BM25V_TAIL_AWARE_PROOF_MAGIC "BM25VU1"
#define BM25V_TAIL_AWARE_PROOF_HEADER_BYTES 104U
#define BM25V_TAIL_AWARE_PROOF_BLOCK_BYTES 32U
#define BM25V_TAIL_AWARE_PROOF_ROW_BYTES 16U
#define BM25V_TAIL_AWARE_PROOF_ROW_VALID 1U
#define BM25V_TAIL_AWARE_PROOF_PADDING_ROW UINT64_MAX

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

typedef struct bm25v_tail_aware_proof_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t block_record_bytes;
    uint32_t proof_payload_bytes;
    uint32_t block_rows;
    uint32_t reserved32;
    uint64_t row_count;
    uint64_t proof_row_count;
    uint64_t block_count;
    uint64_t block_records_offset;
    uint64_t proof_payload_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_tail_aware_proof_header;

typedef struct bm25v_tail_aware_proof_block
{
    uint64_t block_id;
    uint64_t row_start;
    uint64_t row_count;
    float lexical_upper_max;
    uint32_t flags;
} bm25v_tail_aware_proof_block;

typedef struct bm25v_tail_aware_proof_row
{
    uint64_t row_id;
    float lexical_upper;
    uint32_t flags;
} bm25v_tail_aware_proof_row;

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
    sizeof(bm25v_tail_aware_proof_header) ==
        BM25V_TAIL_AWARE_PROOF_HEADER_BYTES,
    "BM25v tail-aware proof header must stay 104 bytes"
);
_Static_assert(
    sizeof(bm25v_tail_aware_proof_block) ==
        BM25V_TAIL_AWARE_PROOF_BLOCK_BYTES,
    "BM25v tail-aware proof block must stay 32 bytes"
);
_Static_assert(
    sizeof(bm25v_tail_aware_proof_row) ==
        BM25V_TAIL_AWARE_PROOF_ROW_BYTES,
    "BM25v tail-aware proof row must stay 16 bytes"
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

static bm25v_bytes
find_tail_aware_section(const uint8_t *data, size_t size)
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
    if (memcmp(extension, BM25V_TAIL_AWARE_PROOF_MAGIC, 8) == 0)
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

            if (memcmp(record->tag, BM25V_TAIL_AWARE_PROOF_MAGIC, 8) == 0)
            {
                if (!range_valid(
                    forest->total_bytes,
                    record->section_offset,
                    record->section_bytes))
                {
                    fprintf(stderr, "invalid BM25VU1 section range\n");
                    exit(2);
                }
                return (bm25v_bytes) {
                    data + metadata_offset + record->section_offset,
                    (size_t) record->section_bytes,
                };
            }
        }
    }
    fprintf(stderr, "BM25VU1 section not found\n");
    exit(2);
}

static const bm25v_tail_aware_proof_header *
validate_tail_aware_section(bm25v_bytes section, uint64_t base_records)
{
    const bm25v_tail_aware_proof_header *header;
    uint64_t expected_block_count;
    uint64_t expected_proof_rows;
    uint64_t expected_payload_offset;
    uint64_t expected_total_bytes;

    if (section.size < sizeof(*header))
    {
        fprintf(stderr, "BM25VU1 section is too small\n");
        exit(2);
    }
    header = (const bm25v_tail_aware_proof_header *) section.data;
    if (memcmp(header->magic, BM25V_TAIL_AWARE_PROOF_MAGIC, 8) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_TAIL_AWARE_PROOF_HEADER_BYTES ||
        header->block_record_bytes != BM25V_TAIL_AWARE_PROOF_BLOCK_BYTES ||
        header->proof_payload_bytes != BM25V_TAIL_AWARE_PROOF_ROW_BYTES ||
        header->block_rows == 0 ||
        header->block_rows > 4096 ||
        header->reserved32 != 0 ||
        header->row_count != base_records)
    {
        fprintf(stderr, "unsupported BM25VU1 header\n");
        exit(2);
    }
    expected_block_count = (
        header->row_count == 0 ? 0 :
        (header->row_count + header->block_rows - 1) / header->block_rows
    );
    expected_proof_rows = expected_block_count * header->block_rows;
    expected_payload_offset = (
        header->header_bytes +
        expected_block_count * header->block_record_bytes
    );
    expected_total_bytes = (
        expected_payload_offset +
        expected_proof_rows * header->proof_payload_bytes
    );
    if (header->block_count != expected_block_count ||
        header->proof_row_count != expected_proof_rows ||
        header->block_records_offset != header->header_bytes ||
        header->proof_payload_offset != expected_payload_offset ||
        header->total_bytes != expected_total_bytes ||
        header->total_bytes != section.size)
    {
        fprintf(stderr, "non-canonical BM25VU1 layout\n");
        exit(2);
    }
    for (uint64_t block_index = 0; block_index < header->block_count;
         block_index++)
    {
        const bm25v_tail_aware_proof_block *block =
            (const bm25v_tail_aware_proof_block *) (
                section.data + header->block_records_offset +
                block_index * header->block_record_bytes
            );
        uint64_t expected_row_start = block_index * header->block_rows;
        uint64_t expected_row_count = header->block_rows;
        float max_seen = 0.0f;

        if (expected_row_start + expected_row_count > header->row_count)
            expected_row_count = header->row_count - expected_row_start;
        if (block->block_id != block_index ||
            block->row_start != expected_row_start ||
            block->row_count != expected_row_count ||
            block->flags != 0 ||
            !isfinite(block->lexical_upper_max) ||
            block->lexical_upper_max < 0.0f)
        {
            fprintf(stderr, "invalid BM25VU1 block record\n");
            exit(2);
        }
        for (uint32_t local = 0; local < header->block_rows; local++)
        {
            uint64_t proof_index = block_index * header->block_rows + local;
            uint64_t expected_row = expected_row_start + local;
            const bm25v_tail_aware_proof_row *row =
                (const bm25v_tail_aware_proof_row *) (
                    section.data + header->proof_payload_offset +
                    proof_index * header->proof_payload_bytes
                );

            if (local < expected_row_count)
            {
                if (row->row_id != expected_row ||
                    row->flags != BM25V_TAIL_AWARE_PROOF_ROW_VALID ||
                    !isfinite(row->lexical_upper) ||
                    row->lexical_upper < 0.0f)
                {
                    fprintf(stderr, "invalid BM25VU1 proof row\n");
                    exit(2);
                }
                if (row->lexical_upper > max_seen)
                    max_seen = row->lexical_upper;
            }
            else if (
                row->row_id != BM25V_TAIL_AWARE_PROOF_PADDING_ROW ||
                row->flags != 0 ||
                row->lexical_upper != 0.0f)
            {
                fprintf(stderr, "invalid BM25VU1 padding row\n");
                exit(2);
            }
        }
        if (max_seen > block->lexical_upper_max + 0.000001f)
        {
            fprintf(stderr, "BM25VU1 block upper is too small\n");
            exit(2);
        }
    }
    return header;
}

static void
print_summary(
    const bm25v_tail_aware_proof_header *header,
    const uint8_t *section)
{
    uint64_t padded = header->proof_row_count - header->row_count;

    printf(
        "{\"format\":\"bm25v_tail_aware_proof_source_v1\","
        "\"row_count\":%llu,"
        "\"proof_row_count\":%llu,"
        "\"block_rows\":%u,"
        "\"block_count\":%llu,"
        "\"proof_payload_bytes\":%u,"
        "\"payload_bytes\":%llu,"
        "\"padded_row_count\":%llu,"
        "\"blocks_sample\":[",
        (unsigned long long) header->row_count,
        (unsigned long long) header->proof_row_count,
        header->block_rows,
        (unsigned long long) header->block_count,
        header->proof_payload_bytes,
        (unsigned long long) (
            header->proof_row_count * header->proof_payload_bytes
        ),
        (unsigned long long) padded
    );
    for (uint64_t index = 0; index < header->block_count && index < 8; index++)
    {
        const bm25v_tail_aware_proof_block *block =
            (const bm25v_tail_aware_proof_block *) (
                section + header->block_records_offset +
                index * header->block_record_bytes
            );

        if (index > 0)
            putchar(',');
        printf(
            "{\"block_id\":%llu,\"row_start\":%llu,"
            "\"row_count\":%llu,\"lexical_upper_max\":%.9g}",
            (unsigned long long) block->block_id,
            (unsigned long long) block->row_start,
            (unsigned long long) block->row_count,
            (double) block->lexical_upper_max
        );
    }
    printf("]}\n");
}

static void
print_projection(
    const bm25v_tail_aware_proof_header *header,
    const uint8_t *section,
    const char *row_csv)
{
    bm25v_u64_list rows = parse_row_list(row_csv, header->row_count);
    bm25v_u64_list blocks = {0};
    size_t printed = 0;

    for (size_t index = 0; index < rows.count; index++)
        u64_list_push(&blocks, rows.items[index] / header->block_rows);
    sort_unique_u64(&blocks);

    printf(
        "{\"projection\":{\"requested_row_count\":%zu,"
        "\"block_count\":%zu,"
        "\"block_rows\":%u,"
        "\"proof_payload_bytes\":%llu,"
        "\"requested_rows\":[",
        rows.count,
        blocks.count,
        header->block_rows,
        (unsigned long long) (
            blocks.count * header->block_rows * header->proof_payload_bytes
        )
    );
    for (size_t index = 0; index < rows.count; index++)
    {
        if (index > 0)
            putchar(',');
        printf("%llu", (unsigned long long) rows.items[index]);
    }
    printf("],\"block_ids\":[");
    for (size_t index = 0; index < blocks.count; index++)
    {
        if (index > 0)
            putchar(',');
        printf("%llu", (unsigned long long) blocks.items[index]);
    }
    printf("],\"rows\":[");
    for (size_t block_index = 0; block_index < blocks.count; block_index++)
    {
        uint64_t block_id = blocks.items[block_index];

        for (uint32_t local = 0; local < header->block_rows; local++)
        {
            uint64_t proof_index = block_id * header->block_rows + local;
            const bm25v_tail_aware_proof_row *row =
                (const bm25v_tail_aware_proof_row *) (
                    section + header->proof_payload_offset +
                    proof_index * header->proof_payload_bytes
                );

            if ((row->flags & BM25V_TAIL_AWARE_PROOF_ROW_VALID) == 0)
                continue;
            if (printed > 0)
                putchar(',');
            printf(
                "{\"row_id\":%llu,\"lexical_upper\":%.9g}",
                (unsigned long long) row->row_id,
                (double) row->lexical_upper
            );
            printed++;
        }
    }
    printf("],\"proof_row_count\":%zu}}\n", printed);
    free(rows.items);
    free(blocks.items);
}

int
main(int argc, char **argv)
{
    uint8_t *data;
    size_t size = 0;
    const bm25v_segment_header *segment;
    bm25v_bytes section;
    const bm25v_tail_aware_proof_header *proof;

    if (argc != 2 && argc != 3)
    {
        fprintf(stderr, "usage: %s SEGMENT [ROW_CSV]\n", argv[0]);
        return 2;
    }
    data = read_entire_file(argv[1], &size);
    segment = (const bm25v_segment_header *) data;
    section = find_tail_aware_section(data, size);
    proof = validate_tail_aware_section(section, segment->base_records);
    if (argc == 2)
        print_summary(proof, section.data);
    else
        print_projection(proof, section.data, argv[2]);
    free(data);
    return 0;
}
