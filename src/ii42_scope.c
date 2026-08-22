#include "ii42_scope.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define II42_SCOPE_MAGIC UINT32_C(0x50435332)
#define II42_SCOPE_VERSION_V2 UINT16_C(2)
#define II42_SCOPE_VERSION_V3 UINT16_C(3)
#define II42_SCOPE_VERSION_V4 UINT16_C(4)
#define II42_SCOPE_VERSION UINT16_C(II42_SCOPE_CURRENT_VERSION)
#define II42_SCOPE_CHECKSUM_OFFSET 72U

static void
ii42_scope_write_u16(uint8_t *bytes, uint16_t value)
{
    bytes[0] = (uint8_t) (value & UINT16_C(0xff));
    bytes[1] = (uint8_t) ((value >> 8) & UINT16_C(0xff));
}

static void
ii42_scope_write_u32(uint8_t *bytes, uint32_t value)
{
    for (size_t index = 0; index < sizeof(value); index++)
    {
        bytes[index] = (uint8_t) (value >> (index * 8U));
    }
}

static void
ii42_scope_write_u64(uint8_t *bytes, uint64_t value)
{
    for (size_t index = 0; index < sizeof(value); index++)
    {
        bytes[index] = (uint8_t) (value >> (index * 8U));
    }
}

static uint16_t
ii42_scope_read_u16(const uint8_t *bytes)
{
    return (uint16_t) bytes[0] |
        (uint16_t) ((uint16_t) bytes[1] << 8);
}

static uint32_t
ii42_scope_read_u32(const uint8_t *bytes)
{
    return (uint32_t) bytes[0] |
        ((uint32_t) bytes[1] << 8) |
        ((uint32_t) bytes[2] << 16) |
        ((uint32_t) bytes[3] << 24);
}

static uint64_t
ii42_scope_read_u64(const uint8_t *bytes)
{
    uint64_t value = 0;

    for (size_t index = 0; index < sizeof(value); index++)
    {
        value |= (uint64_t) bytes[index] << (index * 8U);
    }
    return value;
}

static uint64_t
ii42_scope_checksum(const uint8_t *bytes, size_t size)
{
    uint64_t checksum = UINT64_C(14695981039346656037);

    for (size_t index = 0; index < size; index++)
    {
        uint8_t value =
            index >= II42_SCOPE_CHECKSUM_OFFSET &&
            index < II42_SCOPE_CHECKSUM_OFFSET + sizeof(uint64_t)
                ? 0
                : bytes[index];

        checksum ^= value;
        checksum *= UINT64_C(1099511628211);
    }
    return checksum;
}

static bool
ii42_scope_add_size(size_t *total, size_t value)
{
    if (*total > SIZE_MAX - value)
    {
        return false;
    }
    *total += value;
    return true;
}

static uint8_t
ii42_scope_ascii_lower(uint8_t value)
{
    if (value >= (uint8_t) 'A' && value <= (uint8_t) 'Z')
    {
        return (uint8_t) (value + ((uint8_t) 'a' - (uint8_t) 'A'));
    }
    return value;
}

uint32_t
ii42_scope_ascii_gram_bit(uint8_t first, uint8_t second, uint8_t third)
{
    uint32_t hash = UINT32_C(2166136261);
    const uint8_t gram[3] = {
        ii42_scope_ascii_lower(first),
        ii42_scope_ascii_lower(second),
        ii42_scope_ascii_lower(third)
    };

    for (size_t index = 0; index < sizeof(gram); index++)
    {
        hash ^= gram[index];
        hash *= UINT32_C(16777619);
    }
    return hash % (II42_SCOPE_GRAM_FILTER_BYTES * 8U);
}

bool
ii42_scope_header_is_current(const ii42_scope_header *header)
{
    return header != NULL &&
        header->version == II42_SCOPE_CURRENT_VERSION &&
        header->gram_block_values == II42_SCOPE_GRAM_BLOCK_VALUES &&
        header->gram_filter_bytes == II42_SCOPE_GRAM_FILTER_BYTES;
}

static void
ii42_scope_add_value_grams(
    uint8_t *filter,
    const uint8_t *value,
    uint32_t value_size,
    bool collation_folded
)
{
    bool ascii_only = true;

    if (filter == NULL || value == NULL || value_size < 3)
    {
        return;
    }
    for (uint32_t offset = 0; offset < value_size; offset++)
    {
        if (value[offset] >= UINT8_C(0x80))
        {
            ascii_only = false;
            break;
        }
    }
    if (!ascii_only && !collation_folded)
    {
        /*
         * PostgreSQL UTF-8 ILIKE lowercases complete strings.  Some Unicode
         * characters, such as the Kelvin sign, can therefore match ASCII.
         * Saturating this block preserves the no-false-negative contract
         * without baking a PostgreSQL collation into the durable codec.
         */
        memset(filter, UINT8_MAX, II42_SCOPE_GRAM_FILTER_BYTES);
        return;
    }
    for (uint32_t offset = 0; offset + 2U < value_size; offset++)
    {
        uint32_t bit;
        bit = ii42_scope_ascii_gram_bit(
            value[offset],
            value[offset + 1U],
            value[offset + 2U]
        );
        filter[bit / 8U] |= (uint8_t) (UINT8_C(1) << (bit % 8U));
    }
}

ii42_status
ii42_scope_serialize(
    uint64_t source_authority_checksum,
    uint32_t document_count,
    const ii42_scope_column *columns,
    uint32_t column_count,
    const ii42_scope_value *values,
    uint32_t value_count,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    size_t column_bytes;
    size_t value_bytes;
    size_t dictionary_size = 0;
    size_t gram_filter_size;
    size_t postings_size = 0;
    size_t dictionary_offset;
    size_t gram_filter_offset;
    size_t postings_offset;
    size_t total_size;
    uint8_t *bytes;
    size_t dictionary_cursor = 0;
    size_t postings_cursor = 0;

    if (source_authority_checksum == 0 || document_count == 0 ||
        columns == NULL || column_count == 0 ||
        (value_count > 0 && values == NULL) ||
        bytes_out == NULL || size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    column_bytes = (size_t) column_count * II42_SCOPE_COLUMN_ENTRY_SIZE;
    value_bytes = (size_t) value_count * II42_SCOPE_VALUE_ENTRY_SIZE;
    if (column_bytes / II42_SCOPE_COLUMN_ENTRY_SIZE != column_count ||
        (value_count > 0 &&
         value_bytes / II42_SCOPE_VALUE_ENTRY_SIZE != value_count))
    {
        return II42_ERR_RANGE;
    }
    gram_filter_size = value_count == 0
        ? 0
        : ((size_t) value_count + II42_SCOPE_GRAM_BLOCK_VALUES - 1U) /
            II42_SCOPE_GRAM_BLOCK_VALUES;
    if (gram_filter_size > SIZE_MAX / II42_SCOPE_GRAM_FILTER_BYTES)
    {
        return II42_ERR_RANGE;
    }
    gram_filter_size *= II42_SCOPE_GRAM_FILTER_BYTES;
    for (uint32_t column = 0; column < column_count; column++)
    {
        const ii42_scope_column *input = &columns[column];

        if (input->index_attribute == 0 || input->heap_attribute <= 0 ||
            input->type_oid == 0 || input->name == NULL ||
            input->name_size == 0 ||
            input->first_value > value_count ||
            input->value_count > value_count - input->first_value ||
            (column > 0 &&
             columns[column - 1U].index_attribute >=
                input->index_attribute) ||
            !ii42_scope_add_size(&dictionary_size, input->name_size))
        {
            return II42_ERR_FORMAT;
        }
    }
    for (uint32_t value = 0; value < value_count; value++)
    {
        const ii42_scope_value *input = &values[value];
        uint64_t posting_bytes =
            (uint64_t) input->document_count * sizeof(uint32_t);

        if (input->column_index >= column_count ||
            (input->value_size > 0 && input->value == NULL) ||
            (input->gram_value_size > 0 && input->gram_value == NULL) ||
            input->documents == NULL ||
            input->document_count == 0 ||
            (input->kind != II42_SCOPE_VALUE_SCALAR &&
             input->kind != II42_SCOPE_VALUE_ARRAY_ELEMENT) ||
            !ii42_scope_add_size(&dictionary_size, input->value_size) ||
            posting_bytes > SIZE_MAX ||
            !ii42_scope_add_size(
                &postings_size,
                (size_t) posting_bytes
            ))
        {
            return II42_ERR_FORMAT;
        }
        for (uint32_t document = 0;
             document < input->document_count;
             document++)
        {
            if (input->documents[document] >= document_count ||
                (document > 0 &&
                 input->documents[document - 1U] >=
                    input->documents[document]))
            {
                return II42_ERR_FORMAT;
            }
        }
        if (value > 0)
        {
            const ii42_scope_value *previous = &values[value - 1U];
            int comparison = 0;

            if (previous->column_index == input->column_index &&
                previous->kind == input->kind)
            {
                size_t common = previous->value_size < input->value_size
                    ? previous->value_size
                    : input->value_size;

                comparison = memcmp(previous->value, input->value, common);
                if (comparison == 0)
                {
                    comparison = previous->value_size < input->value_size
                        ? -1
                        : previous->value_size > input->value_size;
                }
            }
            if (previous->column_index > input->column_index ||
                (previous->column_index == input->column_index &&
                 previous->kind > input->kind) ||
                (previous->column_index == input->column_index &&
                 previous->kind == input->kind && comparison >= 0))
            {
                return II42_ERR_FORMAT;
            }
        }
    }
    for (uint32_t column = 0; column < column_count; column++)
    {
        const ii42_scope_column *input = &columns[column];

        for (uint32_t value = input->first_value;
             value < input->first_value + input->value_count;
             value++)
        {
            if (values[value].column_index != column)
            {
                return II42_ERR_FORMAT;
            }
        }
        if ((column == 0 && input->first_value != 0) ||
            (column > 0 && input->first_value !=
                columns[column - 1U].first_value +
                columns[column - 1U].value_count) ||
            (column + 1U == column_count &&
             input->first_value + input->value_count != value_count))
        {
            return II42_ERR_FORMAT;
        }
    }
    total_size = II42_SCOPE_HEADER_SIZE;
    if (!ii42_scope_add_size(&total_size, column_bytes) ||
        !ii42_scope_add_size(&total_size, value_bytes))
    {
        return II42_ERR_RANGE;
    }
    dictionary_offset = total_size;
    if (!ii42_scope_add_size(&total_size, dictionary_size))
    {
        return II42_ERR_RANGE;
    }
    gram_filter_offset = total_size;
    if (!ii42_scope_add_size(&total_size, gram_filter_size))
    {
        return II42_ERR_RANGE;
    }
    postings_offset = total_size;
    if (!ii42_scope_add_size(&total_size, postings_size))
    {
        return II42_ERR_RANGE;
    }
    bytes = calloc(total_size, 1);
    if (bytes == NULL)
    {
        return II42_ERR_NOMEM;
    }
    ii42_scope_write_u32(bytes + 0, II42_SCOPE_MAGIC);
    ii42_scope_write_u16(bytes + 4, II42_SCOPE_VERSION);
    ii42_scope_write_u16(bytes + 6, II42_SCOPE_HEADER_SIZE);
    ii42_scope_write_u16(bytes + 8, II42_SCOPE_COLUMN_ENTRY_SIZE);
    ii42_scope_write_u16(bytes + 10, II42_SCOPE_VALUE_ENTRY_SIZE);
    ii42_scope_write_u16(bytes + 12, II42_SCOPE_GRAM_BLOCK_VALUES);
    ii42_scope_write_u16(bytes + 14, II42_SCOPE_GRAM_FILTER_BYTES);
    ii42_scope_write_u64(bytes + 16, source_authority_checksum);
    ii42_scope_write_u32(bytes + 24, document_count);
    ii42_scope_write_u32(bytes + 28, column_count);
    ii42_scope_write_u32(bytes + 32, value_count);
    ii42_scope_write_u64(bytes + 40, dictionary_offset);
    ii42_scope_write_u64(bytes + 48, dictionary_size);
    ii42_scope_write_u64(bytes + 56, postings_offset);
    ii42_scope_write_u64(bytes + 64, postings_size);
    for (uint32_t column = 0; column < column_count; column++)
    {
        const ii42_scope_column *input = &columns[column];
        uint8_t *entry = bytes + II42_SCOPE_HEADER_SIZE +
            (size_t) column * II42_SCOPE_COLUMN_ENTRY_SIZE;

        ii42_scope_write_u16(entry + 0, input->index_attribute);
        ii42_scope_write_u16(entry + 2, (uint16_t) input->heap_attribute);
        ii42_scope_write_u32(entry + 4, input->type_oid);
        ii42_scope_write_u32(entry + 8, input->element_type_oid);
        ii42_scope_write_u32(entry + 12, input->collation_oid);
        ii42_scope_write_u32(entry + 16, (uint32_t) input->type_modifier);
        ii42_scope_write_u32(entry + 20, (uint32_t) dictionary_cursor);
        ii42_scope_write_u32(entry + 24, input->name_size);
        ii42_scope_write_u32(entry + 28, input->first_value);
        ii42_scope_write_u32(entry + 32, input->value_count);
        memcpy(
            bytes + dictionary_offset + dictionary_cursor,
            input->name,
            input->name_size
        );
        dictionary_cursor += input->name_size;
    }
    for (uint32_t value = 0; value < value_count; value++)
    {
        const ii42_scope_value *input = &values[value];
        uint8_t *entry = bytes + II42_SCOPE_HEADER_SIZE + column_bytes +
            (size_t) value * II42_SCOPE_VALUE_ENTRY_SIZE;

        ii42_scope_write_u32(entry + 0, input->column_index);
        entry[4] = input->kind;
        ii42_scope_write_u32(entry + 8, (uint32_t) dictionary_cursor);
        ii42_scope_write_u32(entry + 12, input->value_size);
        ii42_scope_write_u64(entry + 16, postings_cursor);
        ii42_scope_write_u32(entry + 24, input->document_count);
        if (input->value_size > 0)
        {
            const uint8_t *gram_value = input->gram_value == NULL
                ? input->value
                : input->gram_value;
            uint32_t gram_value_size = input->gram_value == NULL
                ? input->value_size
                : input->gram_value_size;

            memcpy(
                bytes + dictionary_offset + dictionary_cursor,
                input->value,
                input->value_size
            );
            ii42_scope_add_value_grams(
                bytes + gram_filter_offset +
                    ((size_t) value / II42_SCOPE_GRAM_BLOCK_VALUES) *
                        II42_SCOPE_GRAM_FILTER_BYTES,
                gram_value,
                gram_value_size,
                input->gram_value != NULL
            );
        }
        dictionary_cursor += input->value_size;
        for (uint32_t document = 0;
             document < input->document_count;
             document++)
        {
            ii42_scope_write_u32(
                bytes + postings_offset + postings_cursor,
                input->documents[document]
            );
            postings_cursor += sizeof(uint32_t);
        }
    }
    if (dictionary_cursor != dictionary_size ||
        postings_cursor != postings_size)
    {
        free(bytes);
        return II42_ERR_FORMAT;
    }
    ii42_scope_write_u64(bytes + 72, ii42_scope_checksum(bytes, total_size));
    *bytes_out = bytes;
    *size_out = total_size;
    return II42_OK;
}

ii42_status
ii42_scope_header_deserialize(
    const uint8_t *bytes,
    size_t size,
    size_t object_size,
    uint64_t expected_source_authority_checksum,
    ii42_scope_header *header_out
)
{
    ii42_scope_header header;
    uint16_t version;
    uint64_t column_bytes;
    uint64_t value_bytes;
    uint64_t metadata_end;
    uint64_t gram_block_count;
    uint64_t expected_gram_filter_size;

    if (bytes == NULL || header_out == NULL ||
        size < II42_SCOPE_HEADER_SIZE || object_size < size)
    {
        return II42_ERR_INVALID;
    }
    memset(&header, 0, sizeof(header));
    version = ii42_scope_read_u16(bytes + 4);
    if (ii42_scope_read_u32(bytes + 0) != II42_SCOPE_MAGIC ||
        (version != II42_SCOPE_VERSION_V2 &&
         version != II42_SCOPE_VERSION_V3 &&
         version != II42_SCOPE_VERSION_V4 &&
         version != II42_SCOPE_VERSION) ||
        ii42_scope_read_u16(bytes + 6) != II42_SCOPE_HEADER_SIZE ||
        ii42_scope_read_u16(bytes + 8) != II42_SCOPE_COLUMN_ENTRY_SIZE ||
        ii42_scope_read_u16(bytes + 10) != II42_SCOPE_VALUE_ENTRY_SIZE)
    {
        return II42_ERR_FORMAT;
    }
    header.version = version;
    header.gram_block_values = ii42_scope_read_u16(bytes + 12);
    header.gram_filter_bytes = ii42_scope_read_u16(bytes + 14);
    header.source_authority_checksum = ii42_scope_read_u64(bytes + 16);
    header.document_count = ii42_scope_read_u32(bytes + 24);
    header.column_count = ii42_scope_read_u32(bytes + 28);
    header.value_count = ii42_scope_read_u32(bytes + 32);
    header.dictionary_offset = ii42_scope_read_u64(bytes + 40);
    header.dictionary_size = ii42_scope_read_u64(bytes + 48);
    header.postings_offset = ii42_scope_read_u64(bytes + 56);
    header.postings_size = ii42_scope_read_u64(bytes + 64);
    header.object_checksum = ii42_scope_read_u64(bytes + 72);
    header.total_size = object_size;
    column_bytes = (uint64_t) header.column_count *
        II42_SCOPE_COLUMN_ENTRY_SIZE;
    value_bytes = (uint64_t) header.value_count *
        II42_SCOPE_VALUE_ENTRY_SIZE;
    metadata_end = II42_SCOPE_HEADER_SIZE + column_bytes + value_bytes;
    gram_block_count = header.value_count == 0
        ? 0
        : ((uint64_t) header.value_count +
            II42_SCOPE_GRAM_BLOCK_VALUES - 1U) /
            II42_SCOPE_GRAM_BLOCK_VALUES;
    expected_gram_filter_size =
        gram_block_count * II42_SCOPE_GRAM_FILTER_BYTES;
    header.gram_filter_offset =
        header.dictionary_offset + header.dictionary_size;
    header.gram_filter_size = version >= II42_SCOPE_VERSION_V3
        ? expected_gram_filter_size
        : 0;
    if (header.source_authority_checksum == 0 ||
        header.source_authority_checksum !=
            expected_source_authority_checksum ||
        header.document_count == 0 || header.column_count == 0 ||
        metadata_end > object_size ||
        header.dictionary_offset != metadata_end ||
        header.dictionary_size > object_size - metadata_end ||
        header.gram_filter_offset < header.dictionary_offset ||
        header.gram_filter_offset > object_size ||
        header.gram_filter_size >
            object_size - header.gram_filter_offset ||
        header.postings_offset !=
            header.gram_filter_offset + header.gram_filter_size ||
        header.postings_size > object_size - header.postings_offset ||
        header.postings_offset + header.postings_size != object_size ||
        header.object_checksum == 0 || ii42_scope_read_u32(bytes + 36) != 0 ||
        (version == II42_SCOPE_VERSION_V2 &&
         (header.gram_block_values != 0 ||
          header.gram_filter_bytes != 0)) ||
        (version >= II42_SCOPE_VERSION_V3 &&
         (header.gram_block_values != II42_SCOPE_GRAM_BLOCK_VALUES ||
          header.gram_filter_bytes != II42_SCOPE_GRAM_FILTER_BYTES)))
    {
        return II42_ERR_FORMAT;
    }
    *header_out = header;
    return II42_OK;
}

ii42_status
ii42_scope_column_entry_deserialize(
    const uint8_t *bytes,
    size_t size,
    const ii42_scope_header *header,
    uint32_t column_index,
    ii42_scope_column_entry *entry_out
)
{
    const uint8_t *entry;

    if (bytes == NULL || header == NULL || entry_out == NULL ||
        column_index >= header->column_count ||
        size < (size_t) header->column_count *
            II42_SCOPE_COLUMN_ENTRY_SIZE)
    {
        return II42_ERR_INVALID;
    }
    entry = bytes + (size_t) column_index *
        II42_SCOPE_COLUMN_ENTRY_SIZE;
    memset(entry_out, 0, sizeof(*entry_out));
    entry_out->index_attribute = ii42_scope_read_u16(entry + 0);
    entry_out->heap_attribute = (int16_t) ii42_scope_read_u16(entry + 2);
    entry_out->type_oid = ii42_scope_read_u32(entry + 4);
    entry_out->element_type_oid = ii42_scope_read_u32(entry + 8);
    entry_out->collation_oid = ii42_scope_read_u32(entry + 12);
    entry_out->type_modifier = (int32_t) ii42_scope_read_u32(entry + 16);
    entry_out->name_offset = ii42_scope_read_u32(entry + 20);
    entry_out->name_size = ii42_scope_read_u32(entry + 24);
    entry_out->first_value = ii42_scope_read_u32(entry + 28);
    entry_out->value_count = ii42_scope_read_u32(entry + 32);
    if (entry_out->index_attribute == 0 ||
        entry_out->heap_attribute <= 0 || entry_out->type_oid == 0 ||
        entry_out->name_size == 0 ||
        entry_out->name_offset > header->dictionary_size ||
        entry_out->name_size >
            header->dictionary_size - entry_out->name_offset ||
        entry_out->first_value > header->value_count ||
        entry_out->value_count >
            header->value_count - entry_out->first_value ||
        ii42_scope_read_u32(entry + 36) != 0)
    {
        return II42_ERR_FORMAT;
    }
    return II42_OK;
}

ii42_status
ii42_scope_value_entry_deserialize_one(
    const uint8_t *bytes,
    size_t size,
    const ii42_scope_header *header,
    uint32_t value_index,
    ii42_scope_value_entry *entry_out
)
{
    const uint8_t *entry;
    uint64_t posting_bytes;

    if (bytes == NULL || header == NULL || entry_out == NULL ||
        value_index >= header->value_count ||
        size < II42_SCOPE_VALUE_ENTRY_SIZE)
    {
        return II42_ERR_INVALID;
    }
    entry = bytes;
    memset(entry_out, 0, sizeof(*entry_out));
    entry_out->column_index = ii42_scope_read_u32(entry + 0);
    entry_out->kind = entry[4];
    entry_out->value_offset = ii42_scope_read_u32(entry + 8);
    entry_out->value_size = ii42_scope_read_u32(entry + 12);
    entry_out->postings_offset = ii42_scope_read_u64(entry + 16);
    entry_out->document_count = ii42_scope_read_u32(entry + 24);
    posting_bytes = (uint64_t) entry_out->document_count * sizeof(uint32_t);
    if (entry_out->column_index >= header->column_count ||
        (entry_out->kind != II42_SCOPE_VALUE_SCALAR &&
         entry_out->kind != II42_SCOPE_VALUE_ARRAY_ELEMENT) ||
        entry_out->document_count == 0 ||
        entry_out->value_offset > header->dictionary_size ||
        entry_out->value_size >
            header->dictionary_size - entry_out->value_offset ||
        entry_out->postings_offset > header->postings_size ||
        posting_bytes > header->postings_size - entry_out->postings_offset)
    {
        return II42_ERR_FORMAT;
    }
    return II42_OK;
}

ii42_status
ii42_scope_value_entry_deserialize(
    const uint8_t *bytes,
    size_t size,
    const ii42_scope_header *header,
    uint32_t value_index,
    ii42_scope_value_entry *entry_out
)
{
    size_t required_size;

    if (header == NULL || value_index >= header->value_count)
    {
        return II42_ERR_INVALID;
    }
    required_size = (size_t) header->value_count *
        II42_SCOPE_VALUE_ENTRY_SIZE;
    if ((header->value_count > 0 &&
         required_size / II42_SCOPE_VALUE_ENTRY_SIZE !=
            header->value_count) ||
        bytes == NULL || size < required_size)
    {
        return II42_ERR_INVALID;
    }
    return ii42_scope_value_entry_deserialize_one(
        bytes + (size_t) value_index * II42_SCOPE_VALUE_ENTRY_SIZE,
        II42_SCOPE_VALUE_ENTRY_SIZE,
        header,
        value_index,
        entry_out
    );
}

ii42_status
ii42_scope_validate(
    const uint8_t *bytes,
    size_t size,
    uint64_t expected_source_authority_checksum
)
{
    ii42_scope_header header;
    ii42_scope_column_entry previous_column;
    ii42_scope_value_entry previous_value;
    bool have_previous_value = false;
    uint64_t expected_dictionary_offset = 0;
    uint64_t expected_postings_offset = 0;
    uint32_t expected_first_value = 0;
    ii42_status status;

    status = ii42_scope_header_deserialize(
        bytes,
        size,
        size,
        expected_source_authority_checksum,
        &header
    );
    if (status != II42_OK ||
        ii42_scope_read_u64(bytes + 72) != ii42_scope_checksum(bytes, size))
    {
        return status == II42_OK ? II42_ERR_FORMAT : status;
    }
    memset(&previous_column, 0, sizeof(previous_column));
    for (uint32_t column = 0; column < header.column_count; column++)
    {
        ii42_scope_column_entry entry;

        status = ii42_scope_column_entry_deserialize(
            bytes + II42_SCOPE_HEADER_SIZE,
            (size_t) header.column_count * II42_SCOPE_COLUMN_ENTRY_SIZE,
            &header,
            column,
            &entry
        );
        if (status != II42_OK ||
            (column > 0 &&
             previous_column.index_attribute >= entry.index_attribute) ||
            entry.name_offset != expected_dictionary_offset ||
            entry.first_value != expected_first_value)
        {
            return status == II42_OK ? II42_ERR_FORMAT : status;
        }
        expected_dictionary_offset += entry.name_size;
        expected_first_value += entry.value_count;
        previous_column = entry;
    }
    if (expected_first_value != header.value_count)
    {
        return II42_ERR_FORMAT;
    }
    memset(&previous_value, 0, sizeof(previous_value));
    for (uint32_t value = 0; value < header.value_count; value++)
    {
        ii42_scope_value_entry entry;
        const uint8_t *entry_value;
        const uint8_t *previous_entry_value;

        status = ii42_scope_value_entry_deserialize(
            bytes + II42_SCOPE_HEADER_SIZE +
                (size_t) header.column_count *
                    II42_SCOPE_COLUMN_ENTRY_SIZE,
            (size_t) header.value_count * II42_SCOPE_VALUE_ENTRY_SIZE,
            &header,
            value,
            &entry
        );
        if (status != II42_OK)
        {
            return status;
        }
        if (entry.value_offset != expected_dictionary_offset ||
            entry.postings_offset != expected_postings_offset)
        {
            return II42_ERR_FORMAT;
        }
        expected_dictionary_offset += entry.value_size;
        expected_postings_offset +=
            (uint64_t) entry.document_count * sizeof(uint32_t);
        if (entry.column_index >= header.column_count)
        {
            return II42_ERR_FORMAT;
        }
        entry_value = bytes + header.dictionary_offset + entry.value_offset;
        if (have_previous_value &&
            previous_value.column_index == entry.column_index &&
            previous_value.kind == entry.kind)
        {
            size_t common = previous_value.value_size < entry.value_size
                ? previous_value.value_size
                : entry.value_size;
            int comparison;

            previous_entry_value = bytes + header.dictionary_offset +
                previous_value.value_offset;
            comparison = memcmp(previous_entry_value, entry_value, common);
            if (comparison > 0 ||
                (comparison == 0 &&
                 previous_value.value_size >= entry.value_size))
            {
                return II42_ERR_FORMAT;
            }
        }
        else if (have_previous_value &&
            (previous_value.column_index > entry.column_index ||
             (previous_value.column_index == entry.column_index &&
              previous_value.kind > entry.kind)))
        {
            return II42_ERR_FORMAT;
        }
        for (uint32_t document = 0;
             document < entry.document_count;
             document++)
        {
            uint32_t document_id = ii42_scope_read_u32(
                bytes + header.postings_offset + entry.postings_offset +
                    (size_t) document * sizeof(uint32_t)
            );

            if (document_id >= header.document_count ||
                (document > 0 &&
                 ii42_scope_read_u32(
                    bytes + header.postings_offset +
                        entry.postings_offset +
                        (size_t) (document - 1U) * sizeof(uint32_t)
                 ) >= document_id))
            {
                return II42_ERR_FORMAT;
            }
        }
        previous_value = entry;
        have_previous_value = true;
    }
    if (expected_dictionary_offset != header.dictionary_size ||
        expected_postings_offset != header.postings_size)
    {
        return II42_ERR_FORMAT;
    }
    for (uint32_t column = 0; column < header.column_count; column++)
    {
        ii42_scope_column_entry entry;

        status = ii42_scope_column_entry_deserialize(
            bytes + II42_SCOPE_HEADER_SIZE,
            (size_t) header.column_count * II42_SCOPE_COLUMN_ENTRY_SIZE,
            &header,
            column,
            &entry
        );
        if (status != II42_OK)
        {
            return status;
        }
        for (uint32_t value = entry.first_value;
             value < entry.first_value + entry.value_count;
             value++)
        {
            ii42_scope_value_entry value_entry;

            status = ii42_scope_value_entry_deserialize(
                bytes + II42_SCOPE_HEADER_SIZE +
                    (size_t) header.column_count *
                        II42_SCOPE_COLUMN_ENTRY_SIZE,
                (size_t) header.value_count *
                    II42_SCOPE_VALUE_ENTRY_SIZE,
                &header,
                value,
                &value_entry
            );
            if (status != II42_OK || value_entry.column_index != column)
            {
                return status == II42_OK ? II42_ERR_FORMAT : status;
            }
        }
    }
    return II42_OK;
}
