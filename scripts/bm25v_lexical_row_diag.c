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
#define BM25V_LEXICAL_ROW_MAGIC "BM25VR2"
#define BM25V_LEXICAL_ROW_HEADER_BYTES 104U
#define BM25V_LEXICAL_ROW_FIELD_TERM_BYTES 32U
#define BM25V_LEXICAL_ROW_BLOCK_MAGIC "BM25RW1"
#define BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES 112U
#define BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES 32U
#define BM25V_LEXICAL_ROW_BLOCK_REF_BYTES 8U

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

typedef struct bm25v_lexical_row_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t field_term_record_bytes;
    uint32_t posting_record_bytes;
    uint32_t field_term_count;
    uint64_t posting_count;
    uint64_t field_term_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t postings_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_lexical_row_header;

typedef struct bm25v_field_term_record
{
    uint64_t label_offset;
    uint64_t label_bytes;
    uint64_t posting_offset;
    uint64_t posting_count;
} bm25v_field_term_record;

typedef struct bm25v_lexical_row_block_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t label_record_bytes;
    uint32_t block_ref_bytes;
    uint64_t block_rows;
    uint64_t label_count;
    uint64_t block_ref_count;
    uint64_t label_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t block_refs_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_lexical_row_block_header;

typedef struct bm25v_lexical_row_block_label
{
    uint64_t label_offset;
    uint64_t label_bytes;
    uint64_t block_ref_offset;
    uint64_t block_ref_count;
} bm25v_lexical_row_block_label;

typedef struct bm25v_lexical_row_block_ref
{
    uint32_t block_id;
    float upper;
} bm25v_lexical_row_block_ref;

typedef struct bm25v_text_list
{
    char **items;
    size_t count;
} bm25v_text_list;

typedef struct bm25v_float_list
{
    float *items;
    size_t count;
} bm25v_float_list;

typedef struct bm25v_hit
{
    uint64_t row;
    uint64_t doc_id;
    float score;
} bm25v_hit;

typedef struct bm25v_block_upper
{
    float *values;
    uint64_t block_rows;
    uint64_t block_count;
    uint64_t matched_records;
    uint64_t matched_postings;
    uint64_t block_refs;
    bool stored;
} bm25v_block_upper;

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
    sizeof(bm25v_lexical_row_header) == BM25V_LEXICAL_ROW_HEADER_BYTES,
    "BM25v lexical row header must stay 104 bytes"
);
_Static_assert(
    sizeof(bm25v_field_term_record) == BM25V_LEXICAL_ROW_FIELD_TERM_BYTES,
    "BM25v lexical row record must stay 32 bytes"
);
_Static_assert(
    sizeof(bm25v_lexical_row_block_header) ==
        BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES,
    "BM25v lexical row block header must stay 112 bytes"
);
_Static_assert(
    sizeof(bm25v_lexical_row_block_label) ==
        BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES,
    "BM25v lexical row block label record must stay 32 bytes"
);
_Static_assert(
    sizeof(bm25v_lexical_row_block_ref) == BM25V_LEXICAL_ROW_BLOCK_REF_BYTES,
    "BM25v lexical row block ref record must stay 8 bytes"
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

static bm25v_float_list
parse_float_list(const char *text)
{
    bm25v_text_list raw = parse_text_list(text);
    bm25v_float_list list = {0};

    list.count = raw.count;
    list.items = calloc(list.count, sizeof(*list.items));
    if (list.items == NULL)
    {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    for (size_t index = 0; index < raw.count; index++)
    {
        char *end = NULL;

        list.items[index] = strtof(raw.items[index], &end);
        if (end == raw.items[index] || *end != '\0' ||
            !isfinite(list.items[index]))
        {
            fprintf(stderr, "invalid float-list item\n");
            exit(2);
        }
        free(raw.items[index]);
    }
    free(raw.items);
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

static uint64_t
read_uvarint(const uint8_t *data, uint64_t *offset_inout, uint64_t limit)
{
    uint64_t value = 0;
    int shift = 0;

    for (;;)
    {
        uint8_t byte;
        uint64_t chunk;

        if (*offset_inout >= limit)
        {
            fprintf(stderr, "truncated lexical-row varint\n");
            exit(2);
        }
        byte = data[*offset_inout];
        (*offset_inout)++;
        chunk = (uint64_t) (byte & UINT8_C(0x7f));
        if (shift == 63 && chunk > 1)
        {
            fprintf(stderr, "lexical-row varint is too large\n");
            exit(2);
        }
        value |= chunk << shift;
        if ((byte & UINT8_C(0x80)) == 0)
        {
            return value;
        }
        shift += 7;
        if (shift >= 64)
        {
            fprintf(stderr, "lexical-row varint is too large\n");
            exit(2);
        }
    }
}

static const uint8_t *
try_locate_section(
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
    return NULL;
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
    const uint8_t *section = try_locate_section(
        data,
        file_size,
        segment,
        tag,
        section_bytes_out
    );

    if (section == NULL)
    {
        fprintf(stderr, "section not found\n");
        exit(2);
    }
    return section;
}

static void
validate_lexical_row(
    const uint8_t *section,
    uint64_t section_bytes,
    uint64_t base_records
)
{
    const bm25v_lexical_row_header *header =
        (const bm25v_lexical_row_header *) section;
    uint64_t expected_labels_offset;
    uint64_t expected_postings_offset;
    uint64_t previous_end = 0;
    uint64_t decoded_postings = 0;

    if (section_bytes < sizeof(*header) ||
        memcmp(header->magic, BM25V_LEXICAL_ROW_MAGIC, 8) != 0 ||
        header->version != 2 ||
        header->header_bytes != BM25V_LEXICAL_ROW_HEADER_BYTES ||
        header->field_term_record_bytes != BM25V_LEXICAL_ROW_FIELD_TERM_BYTES ||
        header->posting_record_bytes != 0 ||
        header->total_bytes != section_bytes)
    {
        fprintf(stderr, "unsupported BM25VR2 header\n");
        exit(2);
    }
    expected_labels_offset = BM25V_LEXICAL_ROW_HEADER_BYTES +
        (uint64_t) header->field_term_count *
        BM25V_LEXICAL_ROW_FIELD_TERM_BYTES;
    expected_postings_offset = expected_labels_offset + header->labels_bytes;
    if (header->field_term_records_offset !=
            BM25V_LEXICAL_ROW_HEADER_BYTES ||
        header->labels_offset != expected_labels_offset ||
        header->postings_offset != expected_postings_offset ||
        !range_valid(
            section_bytes,
            header->field_term_records_offset,
            (uint64_t) header->field_term_count *
                BM25V_LEXICAL_ROW_FIELD_TERM_BYTES) ||
        !range_valid(section_bytes, header->labels_offset,
            header->labels_bytes) ||
        !range_valid(section_bytes, header->postings_offset,
            header->total_bytes - header->postings_offset))
    {
        fprintf(stderr, "non-canonical BM25VR2 layout\n");
        exit(2);
    }
    for (uint32_t index = 0; index < header->field_term_count; index++)
    {
        const bm25v_field_term_record *record =
            (const bm25v_field_term_record *) (
                section + header->field_term_records_offset +
                (uint64_t) index * sizeof(*record)
            );
        uint64_t payload_pos = header->postings_offset +
            record->posting_offset;
        uint64_t previous_row = 0;
        bool have_previous_row = false;

        if (!range_valid(
                header->labels_bytes,
                record->label_offset,
                record->label_bytes) ||
            record->posting_offset != previous_end)
        {
            fprintf(stderr, "invalid BM25VR2 record\n");
            exit(2);
        }
        decoded_postings += record->posting_count;
        if (decoded_postings > header->posting_count)
        {
            fprintf(stderr, "BM25VR2 posting count overflows\n");
            exit(2);
        }
        for (uint64_t posting = 0; posting < record->posting_count; posting++)
        {
            uint64_t delta = read_uvarint(section, &payload_pos,
                header->total_bytes);
            uint64_t row = have_previous_row ? previous_row + delta : delta;
            float contribution;

            if (!range_valid(header->total_bytes, payload_pos, sizeof(float)))
            {
                fprintf(stderr, "truncated BM25VR2 contribution\n");
                exit(2);
            }
            memcpy(&contribution, section + payload_pos, sizeof(contribution));
            payload_pos += sizeof(float);
            if (row >= base_records ||
                (have_previous_row && row <= previous_row) ||
                !isfinite(contribution) ||
                contribution < 0.0f)
            {
                fprintf(stderr, "invalid BM25VR2 posting\n");
                exit(2);
            }
            previous_row = row;
            have_previous_row = true;
        }
        previous_end = payload_pos - header->postings_offset;
    }
    if (decoded_postings != header->posting_count ||
        previous_end != header->total_bytes - header->postings_offset)
    {
        fprintf(stderr, "BM25VR2 postings are incomplete\n");
        exit(2);
    }
}

static const bm25v_lexical_row_block_header *
validate_lexical_row_block(
    const uint8_t *section,
    uint64_t section_bytes,
    uint64_t base_records,
    uint64_t block_rows
)
{
    const bm25v_lexical_row_block_header *header =
        (const bm25v_lexical_row_block_header *) section;
    uint64_t expected_labels_offset;
    uint64_t expected_block_refs_offset;
    uint64_t block_count;
    uint64_t previous_ref_end = 0;
    const char *previous_label = NULL;
    uint64_t previous_label_bytes = 0;

    if (section_bytes < sizeof(*header) ||
        memcmp(header->magic, BM25V_LEXICAL_ROW_BLOCK_MAGIC, 8) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES ||
        header->label_record_bytes != BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES ||
        header->block_ref_bytes != BM25V_LEXICAL_ROW_BLOCK_REF_BYTES ||
        header->total_bytes != section_bytes ||
        header->block_rows != block_rows ||
        header->block_rows == 0)
    {
        fprintf(stderr, "unsupported BM25RW1 header\n");
        exit(2);
    }
    block_count = (base_records + header->block_rows - 1) / header->block_rows;
    expected_labels_offset = BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES +
        header->label_count * BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES;
    expected_block_refs_offset = expected_labels_offset + header->labels_bytes;
    if (header->label_records_offset != BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES ||
        header->labels_offset != expected_labels_offset ||
        header->block_refs_offset != expected_block_refs_offset ||
        !range_valid(
            section_bytes,
            header->label_records_offset,
            header->label_count * BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES) ||
        !range_valid(section_bytes, header->labels_offset,
            header->labels_bytes) ||
        !range_valid(
            section_bytes,
            header->block_refs_offset,
            header->block_ref_count * BM25V_LEXICAL_ROW_BLOCK_REF_BYTES) ||
        header->block_refs_offset +
            header->block_ref_count * BM25V_LEXICAL_ROW_BLOCK_REF_BYTES !=
            header->total_bytes)
    {
        fprintf(stderr, "non-canonical BM25RW1 layout\n");
        exit(2);
    }
    for (uint64_t index = 0; index < header->label_count; index++)
    {
        const bm25v_lexical_row_block_label *record =
            (const bm25v_lexical_row_block_label *) (
                section + header->label_records_offset +
                index * sizeof(*record)
            );
        const char *label;
        uint32_t previous_block = 0;
        bool have_previous_block = false;

        if (!range_valid(
                header->labels_bytes,
                record->label_offset,
                record->label_bytes) ||
            record->block_ref_offset != previous_ref_end)
        {
            fprintf(stderr, "invalid BM25RW1 label record\n");
            exit(2);
        }
        label = (const char *) (
            section + header->labels_offset + record->label_offset
        );
        if (previous_label != NULL)
        {
            size_t cmp_bytes = (
                previous_label_bytes < record->label_bytes ?
                previous_label_bytes :
                record->label_bytes
            );
            int cmp = memcmp(previous_label, label, cmp_bytes);

            if (cmp > 0 ||
                (cmp == 0 && previous_label_bytes >= record->label_bytes))
            {
                fprintf(stderr, "BM25RW1 labels are not strictly sorted\n");
                exit(2);
            }
        }
        for (uint64_t ref_index = 0;
             ref_index < record->block_ref_count;
             ref_index++)
        {
            uint64_t ref_offset = header->block_refs_offset +
                record->block_ref_offset +
                ref_index * BM25V_LEXICAL_ROW_BLOCK_REF_BYTES;
            const bm25v_lexical_row_block_ref *ref =
                (const bm25v_lexical_row_block_ref *) (section + ref_offset);

            if (!range_valid(section_bytes, ref_offset, sizeof(*ref)) ||
                ref->block_id >= block_count ||
                !isfinite(ref->upper) ||
                ref->upper < 0.0f ||
                (have_previous_block && ref->block_id <= previous_block))
            {
                fprintf(stderr, "invalid BM25RW1 block ref\n");
                exit(2);
            }
            previous_block = ref->block_id;
            have_previous_block = true;
        }
        previous_ref_end = record->block_ref_offset +
            record->block_ref_count * BM25V_LEXICAL_ROW_BLOCK_REF_BYTES;
        previous_label = label;
        previous_label_bytes = record->label_bytes;
    }
    if (previous_ref_end !=
        header->block_ref_count * BM25V_LEXICAL_ROW_BLOCK_REF_BYTES)
    {
        fprintf(stderr, "BM25RW1 refs are incomplete\n");
        exit(2);
    }
    return header;
}

static bool
label_matches(
    const uint8_t *section,
    const bm25v_lexical_row_header *header,
    const bm25v_field_term_record *record,
    const char *label
)
{
    size_t label_bytes = strlen(label);
    const char *stored = (const char *) (
        section + header->labels_offset + record->label_offset
    );

    return record->label_bytes == label_bytes &&
        memcmp(stored, label, label_bytes) == 0;
}

static bool
label_matches_block(
    const uint8_t *section,
    const bm25v_lexical_row_block_header *header,
    const bm25v_lexical_row_block_label *record,
    const char *label
)
{
    size_t label_bytes = strlen(label);
    const char *stored = (const char *) (
        section + header->labels_offset + record->label_offset
    );

    return record->label_bytes == label_bytes &&
        memcmp(stored, label, label_bytes) == 0;
}

static const bm25v_lexical_row_block_label *
find_block_label(
    const uint8_t *section,
    const bm25v_lexical_row_block_header *header,
    const char *label
)
{
    for (uint64_t index = 0; index < header->label_count; index++)
    {
        const bm25v_lexical_row_block_label *record =
            (const bm25v_lexical_row_block_label *) (
                section + header->label_records_offset +
                index * sizeof(*record)
            );

        if (label_matches_block(section, header, record, label))
        {
            return record;
        }
    }
    return NULL;
}

static void
accumulate_stored_block_upper(
    const uint8_t *section,
    const bm25v_lexical_row_block_header *header,
    const bm25v_lexical_row_block_label *record,
    float weight,
    bm25v_block_upper *block_upper
)
{
    for (uint64_t ref_index = 0;
         ref_index < record->block_ref_count;
         ref_index++)
    {
        uint64_t ref_offset = header->block_refs_offset +
            record->block_ref_offset +
            ref_index * BM25V_LEXICAL_ROW_BLOCK_REF_BYTES;
        const bm25v_lexical_row_block_ref *ref =
            (const bm25v_lexical_row_block_ref *) (section + ref_offset);

        block_upper->values[ref->block_id] += weight * ref->upper;
        block_upper->block_refs++;
    }
}

static void
accumulate_record(
    const uint8_t *section,
    const bm25v_lexical_row_header *header,
    const bm25v_field_term_record *record,
    float weight,
    float *scores,
    bm25v_block_upper *block_upper
)
{
    uint64_t payload_pos = header->postings_offset + record->posting_offset;
    uint64_t previous_row = 0;
    bool have_previous_row = false;
    float *record_block_upper = NULL;
    bool *record_block_seen = NULL;
    uint64_t *record_touched_blocks = NULL;
    uint64_t record_touched_count = 0;

    if (block_upper != NULL && block_upper->block_count > 0)
    {
        record_block_upper = calloc(
            (size_t) block_upper->block_count,
            sizeof(*record_block_upper)
        );
        record_block_seen = calloc(
            (size_t) block_upper->block_count,
            sizeof(*record_block_seen)
        );
        record_touched_blocks = calloc(
            (size_t) block_upper->block_count,
            sizeof(*record_touched_blocks)
        );
        if (record_block_upper == NULL ||
            record_block_seen == NULL ||
            record_touched_blocks == NULL)
        {
            fprintf(stderr, "out of memory\n");
            exit(2);
        }
    }

    for (uint64_t index = 0; index < record->posting_count; index++)
    {
        uint64_t delta = read_uvarint(section, &payload_pos,
            header->total_bytes);
        uint64_t row = have_previous_row ? previous_row + delta : delta;
        float contribution;
        float weighted;

        memcpy(&contribution, section + payload_pos, sizeof(contribution));
        payload_pos += sizeof(float);
        weighted = weight * contribution;
        scores[row] += weighted;
        if (block_upper != NULL && block_upper->block_rows > 0)
        {
            uint64_t block = row / block_upper->block_rows;

            if (block >= block_upper->block_count)
            {
                fprintf(stderr, "BM25VR2 block id is out of range\n");
                exit(2);
            }
            if (!record_block_seen[block])
            {
                record_block_seen[block] = true;
                record_touched_blocks[record_touched_count++] = block;
            }
            if (weighted > record_block_upper[block])
            {
                record_block_upper[block] = weighted;
            }
        }
        previous_row = row;
        have_previous_row = true;
    }

    if (block_upper != NULL && block_upper->block_rows > 0)
    {
        for (uint64_t index = 0; index < record_touched_count; index++)
        {
            uint64_t block = record_touched_blocks[index];

            if (record_block_upper[block] > 0.0f)
            {
                block_upper->values[block] += record_block_upper[block];
                block_upper->block_refs++;
            }
        }
    }
    free(record_touched_blocks);
    free(record_block_seen);
    free(record_block_upper);
}

static bool
hit_better(const bm25v_hit *left, const bm25v_hit *right)
{
    if (left->score != right->score)
    {
        return left->score > right->score;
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

int
main(int argc, char **argv)
{
    uint8_t *data;
    float *scores;
    bm25v_hit *hits;
    bm25v_text_list terms;
    bm25v_text_list fields;
    bm25v_float_list weights;
    size_t file_size = 0;
    size_t hit_count = 0;
    size_t k;
    uint64_t block_rows = 0;
    const bm25v_segment_header *segment;
    const bm25v_lexical_row_header *lexical;
    const bm25v_lexical_row_block_header *stored_block = NULL;
    const uint8_t *section;
    const uint8_t *block_section = NULL;
    const uint64_t *doc_ids;
    uint64_t section_bytes = 0;
    uint64_t block_section_bytes = 0;
    bm25v_block_upper block_upper = {0};

    if (argc != 6 && argc != 7)
    {
        fprintf(
            stderr,
            "usage: %s segment query_terms_csv field_names_csv "
            "field_weights_csv k [block_rows]\n",
            argv[0]
        );
        return 2;
    }
    terms = parse_text_list(argv[2]);
    fields = parse_text_list(argv[3]);
    weights = parse_float_list(argv[4]);
    if (fields.count != weights.count)
    {
        fprintf(stderr, "field_names and field_weights length mismatch\n");
        return 2;
    }
    for (size_t index = 0; index < weights.count; index++)
    {
        if (weights.items[index] < 0.0f)
        {
            fprintf(stderr, "field weights must be non-negative\n");
            return 2;
        }
    }
    k = (size_t) strtoull(argv[5], NULL, 10);
    if (k == 0)
    {
        fprintf(stderr, "k must be positive\n");
        return 2;
    }
    if (argc == 7)
    {
        block_rows = strtoull(argv[6], NULL, 10);
        if (block_rows == 0)
        {
            fprintf(stderr, "block_rows must be positive\n");
            return 2;
        }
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
    section = locate_section(
        data,
        file_size,
        segment,
        BM25V_LEXICAL_ROW_MAGIC,
        &section_bytes
    );
    lexical = (const bm25v_lexical_row_header *) section;
    validate_lexical_row(section, section_bytes, segment->base_records);
    if (!range_valid(
            file_size,
            segment->doc_ids_offset,
            segment->base_records * sizeof(uint64_t)))
    {
        fprintf(stderr, "doc id range is invalid\n");
        return 2;
    }
    doc_ids = (const uint64_t *) (data + segment->doc_ids_offset);
    scores = calloc(segment->base_records, sizeof(*scores));
    hits = calloc(k, sizeof(*hits));
    if (scores == NULL || hits == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    if (block_rows > 0)
    {
        block_upper.block_rows = block_rows;
        block_upper.block_count =
            (segment->base_records + block_rows - 1) / block_rows;
        block_upper.values = calloc(
            (size_t) block_upper.block_count,
            sizeof(*block_upper.values)
        );
        if (block_upper.values == NULL)
        {
            fprintf(stderr, "out of memory\n");
            return 2;
        }
        block_section = try_locate_section(
            data,
            file_size,
            segment,
            BM25V_LEXICAL_ROW_BLOCK_MAGIC,
            &block_section_bytes
        );
        if (block_section != NULL)
        {
            const bm25v_lexical_row_block_header *candidate =
                (const bm25v_lexical_row_block_header *) block_section;

            if (block_section_bytes >= sizeof(*candidate) &&
                candidate->block_rows == block_rows)
            {
                stored_block = validate_lexical_row_block(
                    block_section,
                    block_section_bytes,
                    segment->base_records,
                    block_rows
                );
                block_upper.stored = true;
            }
        }
    }

    for (uint32_t record_index = 0;
         record_index < lexical->field_term_count;
         record_index++)
    {
        const bm25v_field_term_record *record =
            (const bm25v_field_term_record *) (
                section + lexical->field_term_records_offset +
                (uint64_t) record_index * sizeof(*record)
            );

        for (size_t field_index = 0; field_index < fields.count; field_index++)
        {
            for (size_t term_index = 0; term_index < terms.count; term_index++)
            {
                char label[1024];
                float weight = weights.items[field_index];
                int label_len;

                if (weight == 0.0f)
                {
                    continue;
                }
                label_len = snprintf(
                        label,
                        sizeof(label),
                        "%s:%s",
                        fields.items[field_index],
                        terms.items[term_index]);
                if (label_len < 0 || label_len >= (int) sizeof(label))
                {
                    fprintf(stderr, "query label is too long\n");
                    return 2;
                }
                if (label_matches(section, lexical, record, label))
                {
                    block_upper.matched_records += block_rows > 0 ? 1 : 0;
                    block_upper.matched_postings += (
                        block_rows > 0 ? record->posting_count : 0
                    );
                    if (stored_block != NULL)
                    {
                        const bm25v_lexical_row_block_label *block_label =
                            find_block_label(block_section, stored_block, label);

                        if (block_label == NULL)
                        {
                            fprintf(stderr, "BM25RW1 missing matched label\n");
                            return 2;
                        }
                        accumulate_stored_block_upper(
                            block_section,
                            stored_block,
                            block_label,
                            weight,
                            &block_upper
                        );
                    }
                    accumulate_record(
                        section,
                        lexical,
                        record,
                        weight,
                        scores,
                        stored_block == NULL && block_rows > 0 ?
                            &block_upper :
                            NULL
                    );
                }
            }
        }
    }

    for (uint64_t row = 0; row < segment->base_records; row++)
    {
        if (scores[row] > 0.0f)
        {
            push_hit(
                hits,
                &hit_count,
                k,
                (bm25v_hit) {
                    .row = row,
                    .doc_id = doc_ids[row],
                    .score = scores[row],
                }
            );
        }
    }
    qsort(hits, hit_count, sizeof(*hits), hit_compare);

    printf(
        "{\"generation_id\":%llu,\"row_count\":%llu,"
        "\"field_term_count\":%u,\"hits\":[",
        (unsigned long long) segment->generation_id,
        (unsigned long long) segment->base_records,
        lexical->field_term_count
    );
    for (size_t index = 0; index < hit_count; index++)
    {
        printf(
            "%s{\"row\":%llu,\"doc_id\":%llu,\"score\":%.9g}",
            index == 0 ? "" : ",",
            (unsigned long long) hits[index].row,
            (unsigned long long) hits[index].doc_id,
            (double) hits[index].score
        );
    }
    printf("]");
    if (block_rows > 0)
    {
        double threshold = hit_count == k && hit_count > 0 ?
            hits[hit_count - 1].score : 0.0;
        uint64_t skippable_blocks = 0;
        uint64_t skippable_rows = 0;
        uint64_t bound_violations = 0;
        double max_safe_block_score = 0.0;

        for (uint64_t block = 0; block < block_upper.block_count; block++)
        {
            uint64_t start = block * block_upper.block_rows;
            uint64_t end = start + block_upper.block_rows;
            double exact_max = 0.0;

            if (end > segment->base_records)
            {
                end = segment->base_records;
            }
            for (uint64_t row = start; row < end; row++)
            {
                if (scores[row] > exact_max)
                {
                    exact_max = scores[row];
                }
            }
            if (exact_max > (double) block_upper.values[block] + 1e-5)
            {
                bound_violations++;
            }
            if (hit_count == k && block_upper.values[block] < threshold)
            {
                skippable_blocks++;
                skippable_rows += end - start;
                if (exact_max > max_safe_block_score)
                {
                    max_safe_block_score = exact_max;
                }
            }
        }
        printf(
            ",\"block_upper\":{\"enabled\":true,"
            "\"source\":\"%s\","
            "\"block_rows\":%llu,\"block_count\":%llu,"
            "\"matched_records\":%llu,\"matched_postings\":%llu,"
            "\"block_refs\":%llu,\"upper_checks\":%llu,"
            "\"skippable_blocks\":%llu,\"skippable_rows\":%llu,"
            "\"threshold\":%.9g,\"max_safe_block_score\":%.9g,"
            "\"bound_violations\":%llu}",
            block_upper.stored ? "stored" : "computed",
            (unsigned long long) block_upper.block_rows,
            (unsigned long long) block_upper.block_count,
            (unsigned long long) block_upper.matched_records,
            (unsigned long long) block_upper.matched_postings,
            (unsigned long long) block_upper.block_refs,
            (unsigned long long) block_upper.block_count,
            (unsigned long long) skippable_blocks,
            (unsigned long long) skippable_rows,
            threshold,
            max_safe_block_score,
            (unsigned long long) bound_violations
        );
    }
    else
    {
        printf(",\"block_upper\":{\"enabled\":false}");
    }
    printf("}\n");

    free(block_upper.values);
    free(hits);
    free(scores);
    free(weights.items);
    free_text_list(&fields);
    free_text_list(&terms);
    free(data);
    return 0;
}
