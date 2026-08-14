#ifndef II42_SEMANTIC_FORWARD_H
#define II42_SEMANTIC_FORWARD_H

#include <stddef.h>
#include <stdint.h>

#include "ii42_core.h"

typedef enum ii42_semantic_forward_operation
{
    II42_SEMANTIC_FORWARD_DOUBLE_PRODUCT = 1,
    II42_SEMANTIC_FORWARD_FLOAT_IMPACT = 2
} ii42_semantic_forward_operation;

typedef struct ii42_semantic_forward_chunk
{
    uint64_t source_authority_checksum;
    uint32_t first_document;
    uint32_t document_count;
    uint32_t posting_count;
    uint32_t *row_offsets;
    uint32_t *term_ids;
    uint8_t *operations;
    double *contributions;
} ii42_semantic_forward_chunk;

typedef struct ii42_semantic_forward_header
{
    uint64_t source_authority_checksum;
    size_t object_size;
    size_t row_offsets_offset;
    size_t row_data_offset;
    uint32_t first_document;
    uint32_t document_count;
    uint32_t posting_count;
    uint32_t quantization_bits;
} ii42_semantic_forward_header;

void ii42_semantic_forward_chunk_init(
    ii42_semantic_forward_chunk *chunk
);

void ii42_semantic_forward_chunk_free(
    ii42_semantic_forward_chunk *chunk
);

ii42_status ii42_semantic_forward_chunk_validate(
    const ii42_semantic_forward_chunk *chunk
);

ii42_status ii42_semantic_forward_chunk_serialize(
    const ii42_semantic_forward_chunk *chunk,
    uint8_t **bytes_out,
    size_t *size_out
);

/* chunk_out must be initialized before this call. */
ii42_status ii42_semantic_forward_chunk_deserialize(
    const uint8_t *bytes,
    size_t size,
    uint64_t expected_source_authority_checksum,
    ii42_semantic_forward_chunk *chunk_out
);

size_t ii42_semantic_forward_header_size(void);

/*
 * Validate the fixed header and derive the serialized array offsets. The
 * enclosing page object remains responsible for authenticating partial range
 * reads; this function validates the semantic layout against object_size.
 */
ii42_status ii42_semantic_forward_header_deserialize(
    const uint8_t *bytes,
    size_t size,
    size_t object_size,
    uint64_t expected_source_authority_checksum,
    ii42_semantic_forward_header *header_out
);

/* Score one independently loaded serialized row. */
ii42_status ii42_semantic_forward_score_row_sorted(
    const uint32_t *term_ids,
    const uint8_t *operations,
    const double *contributions,
    uint32_t posting_count,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
);

ii42_status ii42_semantic_forward_score_row(
    const uint32_t *term_ids,
    const uint8_t *operations,
    const double *contributions,
    uint32_t posting_count,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
);

/* Score one v4 delta-varint/int8 row without materializing it. */
ii42_status ii42_semantic_forward_score_serialized_row_sorted(
    const uint8_t *bytes,
    size_t size,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out,
    uint32_t *posting_count_out
);

/*
 * Exact sparse dot product over root-stable unified additive contributions.
 * Query terms are accumulated in caller order, and same-term contributions
 * retain root authority order. Strictly increasing query IDs use a linear
 * merge; arbitrary caller order retains the exact binary-search path.
 * Contributions may be signed.
 */
ii42_status ii42_semantic_forward_chunk_score(
    const ii42_semantic_forward_chunk *chunk,
    uint32_t document_id,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
);

/*
 * Fast path for a caller-validated query. IDs must be strictly increasing and
 * weights finite. This avoids repeating query validation for every candidate
 * document while retaining the same accumulation order as the generic API.
 */
ii42_status ii42_semantic_forward_chunk_score_sorted(
    const ii42_semantic_forward_chunk *chunk,
    uint32_t document_id,
    const uint32_t *query_ids,
    const float *query_weights,
    size_t query_count,
    float *score_out
);

#endif
