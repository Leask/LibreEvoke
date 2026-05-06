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
#define BM25V_TAIL_COMPACT_MAGIC "BM25VT1"
#define BM25V_TAIL_COMPACT_HEADER_BYTES 120U
#define BM25V_TAIL_COMPACT_LABEL_BYTES 32U
#define BM25V_TAIL_COMPACT_BLOCK_REF_BYTES 24U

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

typedef struct bm25v_tail_compact_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t label_record_bytes;
    uint32_t block_ref_bytes;
    uint32_t block_rows;
    uint32_t reserved32;
    uint64_t label_count;
    uint64_t block_ref_count;
    uint64_t row_ref_count;
    uint64_t label_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t block_refs_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_tail_compact_header;

typedef struct bm25v_tail_compact_label_record
{
    uint64_t label_offset;
    uint64_t label_bytes;
    uint64_t block_ref_offset;
    uint64_t block_ref_count;
} bm25v_tail_compact_label_record;

typedef struct bm25v_tail_compact_block_ref
{
    uint64_t block_id;
    uint64_t row_bitmap;
    float lexical_upper_max;
    uint32_t reserved32;
} bm25v_tail_compact_block_ref;

typedef struct bm25v_text_list
{
    char **items;
    size_t count;
} bm25v_text_list;

typedef struct bm25v_u64_list
{
    uint64_t *items;
    size_t count;
    size_t capacity;
} bm25v_u64_list;

static void u64_list_push(bm25v_u64_list *list, uint64_t value);
static size_t sort_unique_rows(bm25v_u64_list *rows);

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
    sizeof(bm25v_tail_compact_header) == BM25V_TAIL_COMPACT_HEADER_BYTES,
    "BM25v tail-compact header must stay 120 bytes"
);
_Static_assert(
    sizeof(bm25v_tail_compact_label_record) ==
        BM25V_TAIL_COMPACT_LABEL_BYTES,
    "BM25v tail-compact label record must stay 32 bytes"
);
_Static_assert(
    sizeof(bm25v_tail_compact_block_ref) ==
        BM25V_TAIL_COMPACT_BLOCK_REF_BYTES,
    "BM25v tail-compact block ref must stay 16 bytes"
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

static uint32_t
popcount64(uint64_t value)
{
    uint32_t count = 0;

    while (value != 0)
    {
        count += (uint32_t) (value & UINT64_C(1));
        value >>= 1;
    }
    return count;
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

static bm25v_text_list
parse_text_list(const char *text)
{
    bm25v_text_list list = {0};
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
    for (const char *ptr = text; ; ptr++)
    {
        if (*ptr == ',' || *ptr == '\0')
        {
            list.count++;
        }
        if (*ptr == '\0')
        {
            break;
        }
    }
    list.items = calloc(list.count, sizeof(*list.items));
    if (list.items == NULL)
    {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    for (size_t index = 0; index < list.count; index++)
    {
        char *next = strchr(cursor, ',');

        if (next != NULL)
        {
            *next = '\0';
            next++;
        }
        list.items[index] = strdup(cursor);
        if (list.items[index] == NULL || list.items[index][0] == '\0')
        {
            fprintf(stderr, "empty text-list item\n");
            exit(2);
        }
        cursor = next;
    }
    free(copy);
    return list;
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
    sort_unique_rows(&list);
    return list;
}

static void
free_text_list(bm25v_text_list *list)
{
    for (size_t index = 0; index < list->count; index++)
    {
        free(list->items[index]);
    }
    free(list->items);
}

static void
u64_list_push(bm25v_u64_list *list, uint64_t value)
{
    if (list->count == list->capacity)
    {
        size_t next_capacity = list->capacity == 0 ? 64 : list->capacity * 2;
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

static int
u64_compare(const void *left_ptr, const void *right_ptr)
{
    uint64_t left = *(const uint64_t *) left_ptr;
    uint64_t right = *(const uint64_t *) right_ptr;

    if (left < right)
    {
        return -1;
    }
    if (left > right)
    {
        return 1;
    }
    return 0;
}

static const uint8_t *
locate_section(
    const uint8_t *data,
    size_t file_size,
    const bm25v_segment_header *segment,
    const char *tag,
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
    if (memcmp(data + extension_global, tag, 8) == 0)
    {
        *section_bytes_out = extension_bytes;
        return data + extension_global;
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
            if (memcmp(record->tag, tag, 8) == 0)
            {
                uint64_t section_global = forest_offset +
                    record->section_offset;

                if (!range_valid(
                        file_size,
                        section_global,
                        record->section_bytes))
                {
                    fprintf(stderr, "section range is invalid\n");
                    exit(2);
                }
                *section_bytes_out = record->section_bytes;
                return data + section_global;
            }
        }
    }
    fprintf(stderr, "section not found\n");
    exit(2);
}

static const bm25v_tail_compact_header *
validate_tail_compact(
    const uint8_t *section,
    uint64_t section_bytes,
    uint64_t base_records
)
{
    const bm25v_tail_compact_header *header =
        (const bm25v_tail_compact_header *) section;
    uint64_t expected_labels_offset;
    uint64_t expected_block_refs_offset;
    uint64_t expected_total_bytes;
    uint64_t expected_block_ref_offset = 0;
    uint64_t decoded_block_refs = 0;
    uint64_t decoded_rows = 0;

    if (section_bytes < sizeof(*header) ||
        memcmp(header->magic, BM25V_TAIL_COMPACT_MAGIC, 8) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_TAIL_COMPACT_HEADER_BYTES ||
        header->label_record_bytes != BM25V_TAIL_COMPACT_LABEL_BYTES ||
        header->block_ref_bytes != BM25V_TAIL_COMPACT_BLOCK_REF_BYTES ||
        header->reserved32 != 0 ||
        header->block_rows == 0 ||
        header->block_rows > 64 ||
        header->total_bytes != section_bytes)
    {
        fprintf(stderr, "unsupported BM25VT1 header\n");
        exit(2);
    }
    expected_labels_offset = BM25V_TAIL_COMPACT_HEADER_BYTES +
        header->label_count * BM25V_TAIL_COMPACT_LABEL_BYTES;
    expected_block_refs_offset = expected_labels_offset + header->labels_bytes;
    expected_total_bytes = expected_block_refs_offset +
        header->block_ref_count * BM25V_TAIL_COMPACT_BLOCK_REF_BYTES;
    if (header->label_records_offset != BM25V_TAIL_COMPACT_HEADER_BYTES ||
        header->labels_offset != expected_labels_offset ||
        header->block_refs_offset != expected_block_refs_offset ||
        header->total_bytes != expected_total_bytes ||
        !range_valid(section_bytes, header->label_records_offset,
            header->label_count * BM25V_TAIL_COMPACT_LABEL_BYTES) ||
        !range_valid(section_bytes, header->labels_offset,
            header->labels_bytes) ||
        !range_valid(section_bytes, header->block_refs_offset,
            header->block_ref_count * BM25V_TAIL_COMPACT_BLOCK_REF_BYTES))
    {
        fprintf(stderr, "non-canonical BM25VT1 layout\n");
        exit(2);
    }
    for (uint64_t label_index = 0; label_index < header->label_count;
         label_index++)
    {
        const bm25v_tail_compact_label_record *label =
            (const bm25v_tail_compact_label_record *) (
                section + header->label_records_offset +
                label_index * sizeof(*label)
            );
        uint64_t previous_block = 0;
        bool have_previous_block = false;

        if (!range_valid(header->labels_bytes, label->label_offset,
                label->label_bytes) ||
            label->block_ref_offset != expected_block_ref_offset ||
            !range_valid(header->block_ref_count *
                    BM25V_TAIL_COMPACT_BLOCK_REF_BYTES,
                label->block_ref_offset,
                label->block_ref_count *
                    BM25V_TAIL_COMPACT_BLOCK_REF_BYTES))
        {
            fprintf(stderr, "invalid BM25VT1 label record\n");
            exit(2);
        }
        for (uint64_t ref_index = 0; ref_index < label->block_ref_count;
             ref_index++)
        {
            const bm25v_tail_compact_block_ref *ref =
                (const bm25v_tail_compact_block_ref *) (
                    section + header->block_refs_offset +
                    label->block_ref_offset +
                    ref_index * sizeof(*ref)
                );
            uint64_t block_start = (uint64_t) ref->block_id *
                header->block_rows;
            uint32_t valid_bits;

            if ((have_previous_block && ref->block_id <= previous_block) ||
                block_start >= base_records ||
                ref->row_bitmap == 0 ||
                !isfinite(ref->lexical_upper_max) ||
                ref->lexical_upper_max < 0.0f ||
                ref->reserved32 != 0)
            {
                fprintf(stderr, "invalid BM25VT1 block ref\n");
                exit(2);
            }
            valid_bits = (uint32_t) header->block_rows;
            if (base_records - block_start < valid_bits)
            {
                valid_bits = (uint32_t) (base_records - block_start);
            }
            if (valid_bits < 64 && (ref->row_bitmap >> valid_bits) != 0)
            {
                fprintf(stderr, "BM25VT1 bitmap is out of range\n");
                exit(2);
            }
            previous_block = ref->block_id;
            have_previous_block = true;
            decoded_rows += popcount64(ref->row_bitmap);
        }
        expected_block_ref_offset += label->block_ref_count *
            BM25V_TAIL_COMPACT_BLOCK_REF_BYTES;
        decoded_block_refs += label->block_ref_count;
    }
    if (expected_block_ref_offset != header->block_ref_count *
            BM25V_TAIL_COMPACT_BLOCK_REF_BYTES ||
        decoded_block_refs != header->block_ref_count ||
        decoded_rows != header->row_ref_count)
    {
        fprintf(stderr, "BM25VT1 counts are inconsistent\n");
        exit(2);
    }
    return header;
}

static void
print_json_string(const uint8_t *text, uint64_t length)
{
    putchar('"');
    for (uint64_t index = 0; index < length; index++)
    {
        unsigned char ch = text[index];

        if (ch == '"' || ch == '\\')
        {
            putchar('\\');
            putchar(ch);
        }
        else if (ch < 0x20)
        {
            printf("\\u%04x", (unsigned int) ch);
        }
        else
        {
            putchar(ch);
        }
    }
    putchar('"');
}

static void
print_label_summary(
    const uint8_t *section,
    const bm25v_tail_compact_header *header,
    uint64_t label_index
)
{
    const bm25v_tail_compact_label_record *label =
        (const bm25v_tail_compact_label_record *) (
            section + header->label_records_offset +
            label_index * sizeof(*label)
        );
    uint64_t row_count = 0;
    float max_upper = 0.0f;

    for (uint64_t ref_index = 0; ref_index < label->block_ref_count;
         ref_index++)
    {
        const bm25v_tail_compact_block_ref *ref =
            (const bm25v_tail_compact_block_ref *) (
                section + header->block_refs_offset +
                label->block_ref_offset +
                ref_index * sizeof(*ref)
            );

        row_count += popcount64(ref->row_bitmap);
        if (ref->lexical_upper_max > max_upper)
        {
            max_upper = ref->lexical_upper_max;
        }
    }
    printf("{\"label\":");
    print_json_string(
        section + header->labels_offset + label->label_offset,
        label->label_bytes
    );
    printf(
        ",\"block_ref_count\":%llu,\"row_ref_count\":%llu,"
        "\"max_lexical_upper\":%.9g}",
        (unsigned long long) label->block_ref_count,
        (unsigned long long) row_count,
        (double) max_upper
    );
}

static bool
label_selected(
    const uint8_t *section,
    const bm25v_tail_compact_header *header,
    const bm25v_tail_compact_label_record *label,
    const bm25v_text_list *filters
)
{
    const uint8_t *label_text = section + header->labels_offset +
        label->label_offset;

    for (size_t index = 0; index < filters->count; index++)
    {
        const char *filter = filters->items[index];

        if (strlen(filter) == label->label_bytes &&
            memcmp(label_text, filter, label->label_bytes) == 0)
        {
            return true;
        }
    }
    return false;
}

static bool
u64_list_contains(const bm25v_u64_list *list, uint64_t value)
{
    size_t left = 0;
    size_t right = list->count;

    while (left < right)
    {
        size_t mid = left + (right - left) / 2;
        uint64_t item = list->items[mid];

        if (item == value)
        {
            return true;
        }
        if (item < value)
        {
            left = mid + 1;
        }
        else
        {
            right = mid;
        }
    }
    return false;
}

static size_t
append_projection_rows(
    const uint8_t *section,
    const bm25v_tail_compact_header *header,
    const bm25v_text_list *filters,
    const bm25v_u64_list *row_filter,
    bm25v_u64_list *rows,
    bm25v_u64_list *filtered_rows,
    bm25v_u64_list *filtered_blocks,
    size_t *filtered_block_ref_count
)
{
    size_t matched_labels = 0;
    bool have_row_filter = row_filter != NULL && row_filter->count > 0;

    for (uint64_t label_index = 0; label_index < header->label_count;
         label_index++)
    {
        const bm25v_tail_compact_label_record *label =
            (const bm25v_tail_compact_label_record *) (
                section + header->label_records_offset +
                label_index * sizeof(*label)
            );

        if (!label_selected(section, header, label, filters))
        {
            continue;
        }
        matched_labels++;
        for (uint64_t ref_index = 0; ref_index < label->block_ref_count;
             ref_index++)
        {
            const bm25v_tail_compact_block_ref *ref =
                (const bm25v_tail_compact_block_ref *) (
                section + header->block_refs_offset +
                label->block_ref_offset +
                ref_index * sizeof(*ref)
            );
            bool ref_matched_filter = false;

            for (uint32_t bit = 0; bit < header->block_rows; bit++)
            {
                if ((ref->row_bitmap & (UINT64_C(1) << bit)) != 0)
                {
                    uint64_t row = ref->block_id * header->block_rows + bit;

                    u64_list_push(rows, row);
                    if (have_row_filter && u64_list_contains(row_filter, row))
                    {
                        u64_list_push(filtered_rows, row);
                        u64_list_push(filtered_blocks, ref->block_id);
                        ref_matched_filter = true;
                    }
                }
            }
            if (ref_matched_filter)
            {
                (*filtered_block_ref_count)++;
            }
        }
    }
    return matched_labels;
}

static size_t
sort_unique_rows(bm25v_u64_list *rows)
{
    size_t write_index = 0;

    if (rows->count == 0)
    {
        return 0;
    }
    qsort(rows->items, rows->count, sizeof(*rows->items), u64_compare);
    for (size_t read_index = 0; read_index < rows->count; read_index++)
    {
        if (write_index == 0 ||
            rows->items[read_index] != rows->items[write_index - 1])
        {
            rows->items[write_index++] = rows->items[read_index];
        }
    }
    rows->count = write_index;
    return write_index;
}

static void
print_projection(
    const uint8_t *section,
    const bm25v_tail_compact_header *tail,
    const bm25v_text_list *filters,
    const bm25v_u64_list *row_filter
)
{
    bm25v_u64_list rows = {0};
    bm25v_u64_list filtered_rows = {0};
    bm25v_u64_list filtered_blocks = {0};
    size_t filtered_block_ref_count = 0;
    size_t matched_labels = append_projection_rows(
        section,
        tail,
        filters,
        row_filter,
        &rows,
        &filtered_rows,
        &filtered_blocks,
        &filtered_block_ref_count
    );

    sort_unique_rows(&rows);
    sort_unique_rows(&filtered_rows);
    sort_unique_rows(&filtered_blocks);
    printf(
        ",\"projection\":{\"requested_label_count\":%zu,"
        "\"matched_label_count\":%zu,\"row_count\":%zu,\"rows\":[",
        filters->count,
        matched_labels,
        rows.count
    );
    for (size_t index = 0; index < rows.count; index++)
    {
        if (index > 0)
        {
            putchar(',');
        }
        printf("%llu", (unsigned long long) rows.items[index]);
    }
    printf("]");
    if (row_filter != NULL && row_filter->count > 0)
    {
        printf(
            ",\"filtered_projection\":{\"filter_row_count\":%zu,"
            "\"row_count\":%zu,\"block_ref_count\":%zu,"
            "\"block_count\":%zu,\"rows\":[",
            row_filter->count,
            filtered_rows.count,
            filtered_block_ref_count,
            filtered_blocks.count
        );
        for (size_t index = 0; index < filtered_rows.count; index++)
        {
            if (index > 0)
            {
                putchar(',');
            }
            printf("%llu", (unsigned long long) filtered_rows.items[index]);
        }
        printf("]}");
    }
    printf("}");
    free(rows.items);
    free(filtered_rows.items);
    free(filtered_blocks.items);
}

int
main(int argc, char **argv)
{
    uint8_t *data;
    size_t file_size = 0;
    const bm25v_segment_header *segment;
    const uint8_t *section;
    const bm25v_tail_compact_header *tail;
    bm25v_text_list projection_labels = {0};
    bm25v_u64_list projection_row_filter = {0};
    uint64_t section_bytes = 0;
    uint64_t label_limit;

    if (argc != 2 && argc != 3 && argc != 4)
    {
        fprintf(
            stderr,
            "usage: %s SEGMENT [LABELS_CSV] [ROWS_CSV]\n",
            argv[0]
        );
        return 2;
    }
    if (argc == 3)
    {
        projection_labels = parse_text_list(argv[2]);
    }
    if (argc == 4)
    {
        projection_labels = parse_text_list(argv[2]);
        projection_row_filter = parse_u64_list(argv[3]);
    }
    data = read_entire_file(argv[1], &file_size);
    if (!range_valid(file_size, 0, sizeof(*segment)))
    {
        fprintf(stderr, "segment header is outside file\n");
        return 2;
    }
    segment = (const bm25v_segment_header *) data;
    if (memcmp(segment->magic, BM25V_SEGMENT_MAGIC, 8) != 0 ||
        segment->header_bytes != BM25V_SEGMENT_HEADER_BYTES ||
        segment->total_bytes != file_size)
    {
        fprintf(stderr, "unsupported segment header\n");
        free(data);
        return 2;
    }
    section = locate_section(
        data,
        file_size,
        segment,
        BM25V_TAIL_COMPACT_MAGIC,
        &section_bytes
    );
    tail = validate_tail_compact(section, section_bytes, segment->base_records);

    label_limit = tail->label_count < 16 ? tail->label_count : 16;
    printf(
        "{\"format\":\"bm25v_tail_compact_source_v1\","
        "\"row_count\":%llu,\"block_rows\":%u,"
        "\"label_count\":%llu,\"block_ref_count\":%llu,"
        "\"row_ref_count\":%llu,\"labels_sample\":[",
        (unsigned long long) segment->base_records,
        tail->block_rows,
        (unsigned long long) tail->label_count,
        (unsigned long long) tail->block_ref_count,
        (unsigned long long) tail->row_ref_count
    );
    for (uint64_t label_index = 0; label_index < label_limit; label_index++)
    {
        if (label_index > 0)
        {
            putchar(',');
        }
        print_label_summary(section, tail, label_index);
    }
    printf("]");
    if (projection_labels.count > 0)
    {
        print_projection(
            section,
            tail,
            &projection_labels,
            &projection_row_filter
        );
    }
    printf("}\n");
    free_text_list(&projection_labels);
    free(projection_row_filter.items);
    free(data);
    return 0;
}
