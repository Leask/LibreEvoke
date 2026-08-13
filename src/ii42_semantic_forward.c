#include "ii42_semantic_forward.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define II42_SEMANTIC_FORWARD_MAGIC UINT32_C(0x31574653)
#define II42_SEMANTIC_FORWARD_VERSION UINT16_C(3)
#define II42_SEMANTIC_FORWARD_HEADER_SIZE 64U
#define II42_SEMANTIC_FORWARD_CHECKSUM_OFFSET 40U

static void
ii42_semantic_forward_write_u16(uint8_t *bytes, uint16_t value)
{
    bytes[0] = (uint8_t) value;
    bytes[1] = (uint8_t) (value >> 8);
}

static void
ii42_semantic_forward_write_u32(uint8_t *bytes, uint32_t value)
{
    for (size_t index = 0; index < sizeof(value); index++)
    {
        bytes[index] = (uint8_t) (value >> (index * 8));
    }
}

static void
ii42_semantic_forward_write_u64(uint8_t *bytes, uint64_t value)
{
    for (size_t index = 0; index < sizeof(value); index++)
    {
        bytes[index] = (uint8_t) (value >> (index * 8));
    }
}

static uint16_t
ii42_semantic_forward_read_u16(const uint8_t *bytes)
{
    return (uint16_t) bytes[0] | (uint16_t) ((uint16_t) bytes[1] << 8);
}

static uint32_t
ii42_semantic_forward_read_u32(const uint8_t *bytes)
{
    return (uint32_t) bytes[0] |
        ((uint32_t) bytes[1] << 8) |
        ((uint32_t) bytes[2] << 16) |
        ((uint32_t) bytes[3] << 24);
}

static uint64_t
ii42_semantic_forward_read_u64(const uint8_t *bytes)
{
    uint64_t value = 0;

    for (size_t index = 0; index < sizeof(value); index++)
    {
        value |= (uint64_t) bytes[index] << (index * 8);
    }
    return value;
}

static uint64_t
ii42_semantic_forward_checksum(const uint8_t *bytes, size_t size)
{
    uint64_t checksum = UINT64_C(14695981039346656037);

    for (size_t index = 0; index < size; index++)
    {
        uint8_t value =
            index >= II42_SEMANTIC_FORWARD_CHECKSUM_OFFSET &&
            index < II42_SEMANTIC_FORWARD_CHECKSUM_OFFSET + sizeof(uint64_t)
                ? 0
                : bytes[index];

        checksum ^= value;
        checksum *= UINT64_C(1099511628211);
    }
    return checksum;
}

static bool
ii42_semantic_forward_add_size(
    size_t *size,
    uint64_t count,
    size_t width
)
{
    if (count > SIZE_MAX / width || *size > SIZE_MAX - count * width)
    {
        return false;
    }
    *size += (size_t) count * width;
    return true;
}

size_t
ii42_semantic_forward_header_size(void)
{
    return II42_SEMANTIC_FORWARD_HEADER_SIZE;
}

ii42_status
ii42_semantic_forward_header_deserialize(
    const uint8_t *bytes,
    size_t size,
    size_t object_size,
    uint64_t expected_source_authority_checksum,
    ii42_semantic_forward_header *header_out
)
{
    ii42_semantic_forward_header header;
    size_t expected_size = II42_SEMANTIC_FORWARD_HEADER_SIZE;

    if (bytes == NULL || header_out == NULL ||
        size < II42_SEMANTIC_FORWARD_HEADER_SIZE)
    {
        return II42_ERR_INVALID;
    }
    memset(&header, 0, sizeof(header));
    header.first_document = ii42_semantic_forward_read_u32(bytes + 8);
    header.document_count = ii42_semantic_forward_read_u32(bytes + 12);
    header.posting_count = ii42_semantic_forward_read_u32(bytes + 16);
    header.source_authority_checksum =
        ii42_semantic_forward_read_u64(bytes + 24);
    header.object_size = object_size;
    if (ii42_semantic_forward_read_u32(bytes + 0) !=
            II42_SEMANTIC_FORWARD_MAGIC ||
        ii42_semantic_forward_read_u16(bytes + 4) !=
            II42_SEMANTIC_FORWARD_VERSION ||
        ii42_semantic_forward_read_u16(bytes + 6) !=
            II42_SEMANTIC_FORWARD_HEADER_SIZE ||
        header.document_count == 0 ||
        header.first_document > UINT32_MAX - header.document_count ||
        ii42_semantic_forward_read_u32(bytes + 20) != 0 ||
        ii42_semantic_forward_read_u64(bytes + 32) != object_size ||
        ii42_semantic_forward_read_u64(
            bytes + II42_SEMANTIC_FORWARD_CHECKSUM_OFFSET) == 0 ||
        header.source_authority_checksum == 0 ||
        (expected_source_authority_checksum != 0 &&
         header.source_authority_checksum !=
            expected_source_authority_checksum))
    {
        return II42_ERR_FORMAT;
    }
    header.row_offsets_offset = expected_size;
    if (!ii42_semantic_forward_add_size(
            &expected_size,
            (uint64_t) header.document_count + 1U,
            sizeof(uint32_t)))
    {
        return II42_ERR_RANGE;
    }
    header.term_ids_offset = expected_size;
    if (!ii42_semantic_forward_add_size(
            &expected_size,
            header.posting_count,
            sizeof(uint32_t)))
    {
        return II42_ERR_RANGE;
    }
    header.operations_offset = expected_size;
    if (!ii42_semantic_forward_add_size(
            &expected_size,
            header.posting_count,
            sizeof(uint8_t)))
    {
        return II42_ERR_RANGE;
    }
    header.contributions_offset = expected_size;
    if (!ii42_semantic_forward_add_size(
            &expected_size,
            header.posting_count,
            sizeof(double)) ||
        expected_size != object_size)
    {
        return II42_ERR_FORMAT;
    }
    *header_out = header;
    return II42_OK;
}

void
ii42_semantic_forward_chunk_init(ii42_semantic_forward_chunk *chunk)
{
    if (chunk != NULL)
    {
        memset(chunk, 0, sizeof(*chunk));
    }
}

void
ii42_semantic_forward_chunk_free(ii42_semantic_forward_chunk *chunk)
{
    if (chunk == NULL)
    {
        return;
    }
    free(chunk->row_offsets);
    free(chunk->term_ids);
    free(chunk->operations);
    free(chunk->contributions);
    ii42_semantic_forward_chunk_init(chunk);
}

ii42_status
ii42_semantic_forward_chunk_validate(
    const ii42_semantic_forward_chunk *chunk
)
{
    if (chunk == NULL || chunk->source_authority_checksum == 0 ||
        chunk->document_count == 0 || chunk->row_offsets == NULL ||
        (chunk->posting_count > 0 &&
         (chunk->term_ids == NULL || chunk->operations == NULL ||
          chunk->contributions == NULL)) ||
        chunk->first_document > UINT32_MAX - chunk->document_count ||
        chunk->row_offsets[0] != 0 ||
        chunk->row_offsets[chunk->document_count] != chunk->posting_count)
    {
        return II42_ERR_FORMAT;
    }
    for (uint32_t document = 0;
         document < chunk->document_count;
         document++)
    {
        uint32_t start = chunk->row_offsets[document];
        uint32_t end = chunk->row_offsets[document + 1U];

        if (start > end || end > chunk->posting_count)
        {
            return II42_ERR_FORMAT;
        }
        for (uint32_t posting = start; posting < end; posting++)
        {
            if ((chunk->operations[posting] !=
                    II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT &&
                 chunk->operations[posting] !=
                    II42_SEMANTIC_FORWARD_FLOAT_IMPACT) ||
                !isfinite(chunk->contributions[posting]) ||
                (posting > start &&
                 chunk->term_ids[posting - 1U] > chunk->term_ids[posting]))
            {
                return II42_ERR_FORMAT;
            }
        }
    }
    return II42_OK;
}

ii42_status
ii42_semantic_forward_chunk_serialize(
    const ii42_semantic_forward_chunk *chunk,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    uint8_t *bytes;
    size_t size = II42_SEMANTIC_FORWARD_HEADER_SIZE;
    size_t cursor;
    ii42_status status;

    if (bytes_out == NULL || size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    status = ii42_semantic_forward_chunk_validate(chunk);
    if (status != II42_OK)
    {
        return status;
    }
    if (!ii42_semantic_forward_add_size(
            &size,
            (uint64_t) chunk->document_count + 1U,
            sizeof(uint32_t)) ||
        !ii42_semantic_forward_add_size(
            &size,
            chunk->posting_count,
            sizeof(uint32_t)) ||
        !ii42_semantic_forward_add_size(
            &size,
            chunk->posting_count,
            sizeof(uint8_t)) ||
        !ii42_semantic_forward_add_size(
            &size,
            chunk->posting_count,
            sizeof(double)))
    {
        return II42_ERR_RANGE;
    }
    bytes = calloc(size, 1);
    if (bytes == NULL)
    {
        return II42_ERR_NOMEM;
    }
    ii42_semantic_forward_write_u32(bytes + 0, II42_SEMANTIC_FORWARD_MAGIC);
    ii42_semantic_forward_write_u16(bytes + 4, II42_SEMANTIC_FORWARD_VERSION);
    ii42_semantic_forward_write_u16(
        bytes + 6,
        II42_SEMANTIC_FORWARD_HEADER_SIZE
    );
    ii42_semantic_forward_write_u32(bytes + 8, chunk->first_document);
    ii42_semantic_forward_write_u32(bytes + 12, chunk->document_count);
    ii42_semantic_forward_write_u32(bytes + 16, chunk->posting_count);
    ii42_semantic_forward_write_u64(
        bytes + 24,
        chunk->source_authority_checksum
    );
    ii42_semantic_forward_write_u64(bytes + 32, size);
    cursor = II42_SEMANTIC_FORWARD_HEADER_SIZE;
    for (uint32_t index = 0; index <= chunk->document_count; index++)
    {
        ii42_semantic_forward_write_u32(
            bytes + cursor,
            chunk->row_offsets[index]
        );
        cursor += sizeof(uint32_t);
    }
    for (uint32_t index = 0; index < chunk->posting_count; index++)
    {
        ii42_semantic_forward_write_u32(bytes + cursor, chunk->term_ids[index]);
        cursor += sizeof(uint32_t);
    }
    memcpy(bytes + cursor, chunk->operations, chunk->posting_count);
    cursor += chunk->posting_count;
    for (uint32_t index = 0; index < chunk->posting_count; index++)
    {
        uint64_t bits;

        memcpy(&bits, &chunk->contributions[index], sizeof(bits));
        ii42_semantic_forward_write_u64(bytes + cursor, bits);
        cursor += sizeof(uint64_t);
    }
    ii42_semantic_forward_write_u64(
        bytes + II42_SEMANTIC_FORWARD_CHECKSUM_OFFSET,
        ii42_semantic_forward_checksum(bytes, size)
    );
    *bytes_out = bytes;
    *size_out = size;
    return II42_OK;
}

ii42_status
ii42_semantic_forward_chunk_deserialize(
    const uint8_t *bytes,
    size_t size,
    uint64_t expected_source_authority_checksum,
    ii42_semantic_forward_chunk *chunk_out
)
{
    ii42_semantic_forward_chunk chunk;
    size_t expected_size = II42_SEMANTIC_FORWARD_HEADER_SIZE;
    size_t cursor;
    ii42_status status;

    if (bytes == NULL || chunk_out == NULL ||
        size < II42_SEMANTIC_FORWARD_HEADER_SIZE)
    {
        return II42_ERR_INVALID;
    }
    ii42_semantic_forward_chunk_init(&chunk);
    chunk.first_document = ii42_semantic_forward_read_u32(bytes + 8);
    chunk.document_count = ii42_semantic_forward_read_u32(bytes + 12);
    chunk.posting_count = ii42_semantic_forward_read_u32(bytes + 16);
    chunk.source_authority_checksum =
        ii42_semantic_forward_read_u64(bytes + 24);
    if (ii42_semantic_forward_read_u32(bytes + 0) !=
            II42_SEMANTIC_FORWARD_MAGIC ||
        ii42_semantic_forward_read_u16(bytes + 4) !=
            II42_SEMANTIC_FORWARD_VERSION ||
        ii42_semantic_forward_read_u16(bytes + 6) !=
            II42_SEMANTIC_FORWARD_HEADER_SIZE ||
        ii42_semantic_forward_read_u32(bytes + 20) != 0 ||
        ii42_semantic_forward_read_u64(bytes + 32) != size ||
        ii42_semantic_forward_read_u64(
            bytes + II42_SEMANTIC_FORWARD_CHECKSUM_OFFSET) !=
            ii42_semantic_forward_checksum(bytes, size) ||
        (expected_source_authority_checksum != 0 &&
         chunk.source_authority_checksum !=
            expected_source_authority_checksum) ||
        !ii42_semantic_forward_add_size(
            &expected_size,
            (uint64_t) chunk.document_count + 1U,
            sizeof(uint32_t)) ||
        !ii42_semantic_forward_add_size(
            &expected_size,
            chunk.posting_count,
            sizeof(uint32_t)) ||
        !ii42_semantic_forward_add_size(
            &expected_size,
            chunk.posting_count,
            sizeof(uint8_t)) ||
        !ii42_semantic_forward_add_size(
            &expected_size,
            chunk.posting_count,
            sizeof(double)) ||
        expected_size != size)
    {
        return II42_ERR_FORMAT;
    }
    chunk.row_offsets = calloc(
        (size_t) chunk.document_count + 1U,
        sizeof(*chunk.row_offsets)
    );
    if (chunk.posting_count > 0)
    {
        chunk.term_ids = malloc(
            (size_t) chunk.posting_count * sizeof(*chunk.term_ids)
        );
        chunk.operations = malloc(
            (size_t) chunk.posting_count * sizeof(*chunk.operations)
        );
        chunk.contributions = malloc(
            (size_t) chunk.posting_count * sizeof(*chunk.contributions)
        );
    }
    if (chunk.row_offsets == NULL ||
        (chunk.posting_count > 0 &&
         (chunk.term_ids == NULL || chunk.operations == NULL ||
          chunk.contributions == NULL)))
    {
        ii42_semantic_forward_chunk_free(&chunk);
        return II42_ERR_NOMEM;
    }
    cursor = II42_SEMANTIC_FORWARD_HEADER_SIZE;
    for (uint32_t index = 0; index <= chunk.document_count; index++)
    {
        chunk.row_offsets[index] = ii42_semantic_forward_read_u32(
            bytes + cursor
        );
        cursor += sizeof(uint32_t);
    }
    for (uint32_t index = 0; index < chunk.posting_count; index++)
    {
        chunk.term_ids[index] = ii42_semantic_forward_read_u32(bytes + cursor);
        cursor += sizeof(uint32_t);
    }
    memcpy(chunk.operations, bytes + cursor, chunk.posting_count);
    cursor += chunk.posting_count;
    for (uint32_t index = 0; index < chunk.posting_count; index++)
    {
        uint64_t bits = ii42_semantic_forward_read_u64(bytes + cursor);

        memcpy(&chunk.contributions[index], &bits, sizeof(bits));
        cursor += sizeof(uint64_t);
    }
    status = ii42_semantic_forward_chunk_validate(&chunk);
    if (status != II42_OK)
    {
        ii42_semantic_forward_chunk_free(&chunk);
        return status;
    }
    ii42_semantic_forward_chunk_free(chunk_out);
    *chunk_out = chunk;
    return II42_OK;
}

ii42_status
ii42_semantic_forward_score_row_sorted(
    const uint32_t *term_ids,
    const uint8_t *operations,
    const double *contributions,
    uint32_t posting_count,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
)
{
    uint32_t posting;
    size_t query = 0;
    float score = 0.0f;

    if (query_ids == NULL || query_weights == NULL || score_out == NULL ||
        (posting_count > 0 &&
         (term_ids == NULL || operations == NULL || contributions == NULL)))
    {
        return II42_ERR_INVALID;
    }
    posting = 0;
    while (posting < posting_count && query < query_count)
    {
        if ((posting > 0 && term_ids[posting - 1U] > term_ids[posting]) ||
            (operations[posting] !=
                II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT &&
             operations[posting] != II42_SEMANTIC_FORWARD_FLOAT_IMPACT) ||
            !isfinite(contributions[posting]))
        {
            return II42_ERR_FORMAT;
        }
        if (term_ids[posting] < query_ids[query])
        {
            posting++;
            continue;
        }
        if (term_ids[posting] > query_ids[query])
        {
            query++;
            continue;
        }
        do
        {
            if (operations[posting] ==
                II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT)
            {
                score += (float) (
                    contributions[posting] * (double) query_weights[query]
                );
            }
            else
            {
                float impact = (float) contributions[posting];

                score += query_weights[query] * impact;
            }
            posting++;
        }
        while (posting < posting_count &&
               term_ids[posting] == query_ids[query]);
        query++;
    }
    while (posting < posting_count)
    {
        if ((posting > 0 && term_ids[posting - 1U] > term_ids[posting]) ||
            (operations[posting] !=
                II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT &&
             operations[posting] != II42_SEMANTIC_FORWARD_FLOAT_IMPACT) ||
            !isfinite(contributions[posting]))
        {
            return II42_ERR_FORMAT;
        }
        posting++;
    }
    if (!isfinite(score) || score > FLT_MAX || score < -FLT_MAX)
    {
        return II42_ERR_RANGE;
    }
    *score_out = score;
    return II42_OK;
}

ii42_status
ii42_semantic_forward_score_row(
    const uint32_t *term_ids,
    const uint8_t *operations,
    const double *contributions,
    uint32_t posting_count,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
)
{
    bool query_is_sorted = true;
    float score = 0.0f;

    if (query_ids == NULL || query_weights == NULL || score_out == NULL ||
        (posting_count > 0 &&
         (term_ids == NULL || operations == NULL || contributions == NULL)))
    {
        return II42_ERR_INVALID;
    }
    for (size_t query = 0; query < query_count; query++)
    {
        if (!isfinite(query_weights[query]))
        {
            return II42_ERR_INVALID;
        }
        if (query > 0 && query_ids[query - 1U] >= query_ids[query])
        {
            query_is_sorted = false;
        }
    }
    if (query_is_sorted)
    {
        return ii42_semantic_forward_score_row_sorted(
            term_ids,
            operations,
            contributions,
            posting_count,
            query_ids,
            query_weights,
            query_count,
            score_out
        );
    }
    for (uint32_t posting = 0; posting < posting_count; posting++)
    {
        if ((posting > 0 && term_ids[posting - 1U] > term_ids[posting]) ||
            (operations[posting] !=
                II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT &&
             operations[posting] != II42_SEMANTIC_FORWARD_FLOAT_IMPACT) ||
            !isfinite(contributions[posting]))
        {
            return II42_ERR_FORMAT;
        }
    }
    for (size_t query = 0; query < query_count; query++)
    {
        uint32_t left = 0;
        uint32_t right = posting_count;
        uint32_t posting;

        while (left < right)
        {
            uint32_t middle = left + (right - left) / 2U;

            if (term_ids[middle] < query_ids[query])
            {
                left = middle + 1U;
            }
            else
            {
                right = middle;
            }
        }
        posting = left;
        while (posting < posting_count &&
               term_ids[posting] == query_ids[query])
        {
            if (operations[posting] ==
                II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT)
            {
                score += (float) (
                    contributions[posting] * (double) query_weights[query]
                );
            }
            else
            {
                score += query_weights[query] *
                    (float) contributions[posting];
            }
            posting++;
        }
    }
    if (!isfinite(score) || score > FLT_MAX || score < -FLT_MAX)
    {
        return II42_ERR_RANGE;
    }
    *score_out = score;
    return II42_OK;
}

ii42_status
ii42_semantic_forward_chunk_score_sorted(
    const ii42_semantic_forward_chunk *chunk,
    uint32_t document_id,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
)
{
    uint32_t row;
    uint32_t row_start;
    uint32_t row_end;

    if (chunk == NULL || query_ids == NULL || query_weights == NULL ||
        score_out == NULL ||
        document_id < chunk->first_document ||
        document_id >= chunk->first_document + chunk->document_count)
    {
        return II42_ERR_INVALID;
    }
    row = document_id - chunk->first_document;
    row_start = chunk->row_offsets[row];
    row_end = chunk->row_offsets[row + 1U];
    return ii42_semantic_forward_score_row_sorted(
        row_end > row_start ? chunk->term_ids + row_start : NULL,
        row_end > row_start ? chunk->operations + row_start : NULL,
        row_end > row_start ? chunk->contributions + row_start : NULL,
        row_end - row_start,
        query_ids,
        query_weights,
        query_count,
        score_out
    );
}

ii42_status
ii42_semantic_forward_chunk_score(
    const ii42_semantic_forward_chunk *chunk,
    uint32_t document_id,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
)
{
    uint32_t row;
    uint32_t row_start;
    uint32_t row_end;
    bool query_is_sorted = true;
    float score = 0.0f;

    if (chunk == NULL || query_ids == NULL || query_weights == NULL ||
        score_out == NULL ||
        document_id < chunk->first_document ||
        document_id >= chunk->first_document + chunk->document_count)
    {
        return II42_ERR_INVALID;
    }
    row = document_id - chunk->first_document;
    row_start = chunk->row_offsets[row];
    row_end = chunk->row_offsets[row + 1U];
    for (size_t query = 0; query < query_count; query++)
    {
        if (!isfinite(query_weights[query]))
        {
            return II42_ERR_INVALID;
        }
        if (query > 0 && query_ids[query - 1U] >= query_ids[query])
        {
            query_is_sorted = false;
        }
    }
    if (query_is_sorted)
    {
        return ii42_semantic_forward_chunk_score_sorted(
            chunk,
            document_id,
            query_ids,
            query_weights,
            query_count,
            score_out
        );
    }
    for (size_t query = 0; query < query_count; query++)
    {
        uint32_t left = row_start;
        uint32_t right = row_end;
        uint32_t posting;

        while (left < right)
        {
            uint32_t middle = left + (right - left) / 2U;

            if (chunk->term_ids[middle] < query_ids[query])
            {
                left = middle + 1U;
            }
            else
            {
                right = middle;
            }
        }
        posting = left;
        while (posting < row_end &&
               chunk->term_ids[posting] == query_ids[query])
        {
            if (chunk->operations[posting] ==
                II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT)
            {
                score += (float) (
                    chunk->contributions[posting] *
                    (double) query_weights[query]
                );
            }
            else
            {
                float impact = (float) chunk->contributions[posting];

                score += query_weights[query] * impact;
            }
            posting++;
        }
    }
    if (!isfinite(score) || score > FLT_MAX || score < -FLT_MAX)
    {
        return II42_ERR_RANGE;
    }
    *score_out = (float) score;
    return II42_OK;
}
