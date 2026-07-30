#include "ii42_segments.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define II42_SEGMENT_MANIFEST_MAGIC UINT32_C(0x4D534932)
#define II42_SEGMENT_MANIFEST_HEADER_SIZE 208U
#define II42_SEGMENT_DESCRIPTOR_SIZE 104U
#define II42_SEGMENT_CHECKSUM_OFFSET 200U
#define II42_TERM_DIRECTORY_MAGIC UINT32_C(0x44544932)
#define II42_TERM_DIRECTORY_VERSION UINT16_C(2)
#define II42_TERM_DIRECTORY_HEADER_SIZE 64U
#define II42_TERM_EXTENT_DESCRIPTOR_SIZE 24U
#define II42_TERM_DIRECTORY_CHECKSUM_OFFSET 48U

#define II42_SEGMENT_MANIFEST_KNOWN_FLAGS                              \
    (II42_SEGMENT_MANIFEST_FLAG_SAE |                                 \
     II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY |                      \
     II42_SEGMENT_MANIFEST_FLAG_NEUTRAL_FOLD |                        \
     II42_SEGMENT_MANIFEST_FLAG_IMPACT_FOLD)

#define II42_SEGMENT_KNOWN_FLAGS                                       \
    (II42_SEGMENT_FLAG_ACTIVE |                                       \
     II42_SEGMENT_FLAG_SEALED |                                       \
     II42_SEGMENT_FLAG_LEXICAL |                                      \
     II42_SEGMENT_FLAG_SEMANTIC |                                     \
     II42_SEGMENT_FLAG_PENDING |                                      \
     II42_SEGMENT_FLAG_RETIREMENTS |                                  \
     II42_SEGMENT_FLAG_QUARANTINE)

#define II42_DOCUMENT_VERSION_KNOWN_FLAGS                             \
    (II42_DOCUMENT_VERSION_FLAG_SEMANTIC_PENDING |                    \
     II42_DOCUMENT_VERSION_FLAG_SEMANTIC_COMPLETE |                   \
     II42_DOCUMENT_VERSION_FLAG_SEMANTIC_QUARANTINED |                \
     II42_DOCUMENT_VERSION_FLAG_FROZEN_XID)

#define II42_DOCUMENT_RETIREMENT_KNOWN_FLAGS                          \
    II42_DOCUMENT_RETIREMENT_FLAG_FROZEN_XID

static void
ii42_write_u16_le(uint8_t *dst, uint16_t value)
{
    dst[0] = (uint8_t) (value & UINT16_C(0x00FF));
    dst[1] = (uint8_t) ((value >> 8) & UINT16_C(0x00FF));
}

static void
ii42_write_u32_le(uint8_t *dst, uint32_t value)
{
    dst[0] = (uint8_t) (value & UINT32_C(0x000000FF));
    dst[1] = (uint8_t) ((value >> 8) & UINT32_C(0x000000FF));
    dst[2] = (uint8_t) ((value >> 16) & UINT32_C(0x000000FF));
    dst[3] = (uint8_t) ((value >> 24) & UINT32_C(0x000000FF));
}

static void
ii42_write_u64_le(uint8_t *dst, uint64_t value)
{
    size_t i;

    for (i = 0; i < sizeof(value); i++)
    {
        dst[i] = (uint8_t) ((value >> (i * 8)) & UINT64_C(0xFF));
    }
}

static uint16_t
ii42_read_u16_le(const uint8_t *src)
{
    return (uint16_t) src[0] |
           (uint16_t) ((uint16_t) src[1] << 8);
}

static uint32_t
ii42_read_u32_le(const uint8_t *src)
{
    return (uint32_t) src[0] |
           ((uint32_t) src[1] << 8) |
           ((uint32_t) src[2] << 16) |
           ((uint32_t) src[3] << 24);
}

static uint64_t
ii42_read_u64_le(const uint8_t *src)
{
    uint64_t value = 0;
    size_t i;

    for (i = 0; i < sizeof(value); i++)
    {
        value |= (uint64_t) src[i] << (i * 8);
    }
    return value;
}

static bool
ii42_checked_add_size(size_t left, size_t right, size_t *result_out)
{
    if (result_out == NULL || left > SIZE_MAX - right)
    {
        return false;
    }
    *result_out = left + right;
    return true;
}

static bool
ii42_checked_mul_size(size_t left, size_t right, size_t *result_out)
{
    if (result_out == NULL)
    {
        return false;
    }
    if (left == 0 || right == 0)
    {
        *result_out = 0;
        return true;
    }
    if (left > SIZE_MAX / right)
    {
        return false;
    }
    *result_out = left * right;
    return true;
}

static uint64_t
ii42_checksum_update(uint64_t checksum, const uint8_t *bytes, size_t len)
{
    size_t i;

    for (i = 0; i < len; i++)
    {
        checksum ^= bytes[i];
        checksum *= UINT64_C(1099511628211);
    }
    return checksum;
}

static uint64_t
ii42_manifest_checksum(const uint8_t *bytes, size_t size)
{
    static const uint8_t zeros[sizeof(uint64_t)] = {0};
    uint64_t checksum = UINT64_C(14695981039346656037);

    checksum = ii42_checksum_update(
        checksum,
        bytes,
        II42_SEGMENT_CHECKSUM_OFFSET
    );
    checksum = ii42_checksum_update(checksum, zeros, sizeof(zeros));
    checksum = ii42_checksum_update(
        checksum,
        bytes + II42_SEGMENT_CHECKSUM_OFFSET + sizeof(uint64_t),
        size - II42_SEGMENT_CHECKSUM_OFFSET - sizeof(uint64_t)
    );
    return checksum;
}

static uint64_t
ii42_checksum_with_zero_range(
    const uint8_t *bytes,
    size_t size,
    size_t zero_offset,
    size_t zero_size
)
{
    static const uint8_t zeros[sizeof(uint64_t)] = {0};
    uint64_t checksum = UINT64_C(14695981039346656037);

    if (zero_size != sizeof(zeros))
    {
        return 0;
    }
    checksum = ii42_checksum_update(checksum, bytes, zero_offset);
    checksum = ii42_checksum_update(checksum, zeros, sizeof(zeros));
    checksum = ii42_checksum_update(
        checksum,
        bytes + zero_offset + zero_size,
        size - zero_offset - zero_size
    );
    return checksum;
}

static bool
ii42_block_range_is_valid(uint32_t start_block, uint32_t block_count)
{
    if (block_count == 0)
    {
        return start_block == 0;
    }
    if (start_block == 0)
    {
        return false;
    }
    return start_block <= UINT32_MAX - block_count;
}

static bool
ii42_block_ranges_overlap(
    uint32_t left_start,
    uint32_t left_count,
    uint32_t right_start,
    uint32_t right_count
)
{
    uint64_t left_end;
    uint64_t right_end;

    if (left_count == 0 || right_count == 0)
    {
        return false;
    }
    left_end = (uint64_t) left_start + left_count;
    right_end = (uint64_t) right_start + right_count;
    return (uint64_t) left_start < right_end &&
           (uint64_t) right_start < left_end;
}

static bool
ii42_flag_matches_range(
    uint32_t flags,
    uint32_t flag,
    uint32_t start_block,
    uint32_t block_count
)
{
    bool has_flag = (flags & flag) != 0;
    bool has_range = start_block != 0 && block_count != 0;

    return has_flag == has_range;
}

void
ii42_segment_manifest_init(ii42_segment_manifest *manifest)
{
    if (manifest != NULL)
    {
        memset(manifest, 0, sizeof(*manifest));
    }
}

void
ii42_segment_manifest_free(ii42_segment_manifest *manifest)
{
    if (manifest == NULL)
    {
        return;
    }
    free(manifest->segments);
    free(manifest->doc_frequencies);
    memset(manifest, 0, sizeof(*manifest));
}

ii42_status
ii42_segment_manifest_validate(const ii42_segment_manifest *manifest)
{
    uint32_t active_segments = 0;
    uint32_t i;

    if (manifest == NULL)
    {
        return II42_ERR_INVALID;
    }
    if ((manifest->flags & ~II42_SEGMENT_MANIFEST_KNOWN_FLAGS) != 0 ||
        manifest->manifest_id == 0 ||
        (manifest->parent_manifest_id != 0 &&
         manifest->parent_manifest_id >= manifest->manifest_id) ||
        manifest->statistics_epoch == 0 ||
        manifest->segment_count > II42_SEGMENT_MANIFEST_MAX_SEGMENTS ||
        (manifest->segment_count > 0 && manifest->segments == NULL) ||
        (manifest->vocab_size > 0 && manifest->doc_frequencies == NULL) ||
        manifest->visible_document_count >
            manifest->document_slot_count ||
        manifest->document_slot_count > UINT32_MAX ||
        manifest->reclaim_before_sequence > manifest->max_sequence ||
        manifest->neutral_fold_coverage > manifest->max_sequence ||
        manifest->impact_fold_coverage > manifest->max_sequence)
    {
        return II42_ERR_FORMAT;
    }
    if (!ii42_flag_matches_range(
            manifest->flags,
            II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY,
            manifest->term_directory_start_block,
            manifest->term_directory_block_count) ||
        !ii42_flag_matches_range(
            manifest->flags,
            II42_SEGMENT_MANIFEST_FLAG_NEUTRAL_FOLD,
            manifest->neutral_fold_start_block,
            manifest->neutral_fold_block_count) ||
        !ii42_flag_matches_range(
            manifest->flags,
            II42_SEGMENT_MANIFEST_FLAG_IMPACT_FOLD,
            manifest->impact_fold_start_block,
            manifest->impact_fold_block_count))
    {
        return II42_ERR_FORMAT;
    }
    if (!ii42_block_range_is_valid(
            manifest->term_directory_start_block,
            manifest->term_directory_block_count) ||
        !ii42_block_range_is_valid(
            manifest->neutral_fold_start_block,
            manifest->neutral_fold_block_count) ||
        !ii42_block_range_is_valid(
            manifest->impact_fold_start_block,
            manifest->impact_fold_block_count))
    {
        return II42_ERR_FORMAT;
    }
    if (manifest->segment_count > 0 &&
        manifest->vocab_size > 0 &&
        (manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY) == 0)
    {
        return II42_ERR_FORMAT;
    }
    if ((manifest->flags & II42_SEGMENT_MANIFEST_FLAG_IMPACT_FOLD) != 0 &&
        ((manifest->flags &
          II42_SEGMENT_MANIFEST_FLAG_NEUTRAL_FOLD) == 0 ||
         manifest->impact_statistics_epoch != manifest->statistics_epoch))
    {
        return II42_ERR_FORMAT;
    }
    if (ii42_block_ranges_overlap(
            manifest->term_directory_start_block,
            manifest->term_directory_block_count,
            manifest->neutral_fold_start_block,
            manifest->neutral_fold_block_count) ||
        ii42_block_ranges_overlap(
            manifest->term_directory_start_block,
            manifest->term_directory_block_count,
            manifest->impact_fold_start_block,
            manifest->impact_fold_block_count) ||
        ii42_block_ranges_overlap(
            manifest->neutral_fold_start_block,
            manifest->neutral_fold_block_count,
            manifest->impact_fold_start_block,
            manifest->impact_fold_block_count))
    {
        return II42_ERR_FORMAT;
    }

    for (i = 0; i < manifest->vocab_size; i++)
    {
        if ((uint64_t) manifest->doc_frequencies[i] >
            manifest->visible_document_count)
        {
            return II42_ERR_FORMAT;
        }
    }

    for (i = 0; i < manifest->segment_count; i++)
    {
        const ii42_segment_descriptor *segment = &manifest->segments[i];
        uint32_t j;

        if (segment->segment_id == 0 ||
            segment->min_sequence == 0 ||
            segment->min_sequence > segment->max_sequence ||
            segment->max_sequence > manifest->max_sequence ||
            segment->payload_checksum == 0 ||
            segment->payload_bytes == 0 ||
            (segment->flags & ~II42_SEGMENT_KNOWN_FLAGS) != 0 ||
            (segment->flags &
             (II42_SEGMENT_FLAG_LEXICAL |
              II42_SEGMENT_FLAG_SEMANTIC |
              II42_SEGMENT_FLAG_RETIREMENTS)) == 0 ||
            !ii42_block_range_is_valid(
                segment->start_block,
                segment->block_count))
        {
            return II42_ERR_FORMAT;
        }
        if ((segment->flags & II42_SEGMENT_FLAG_ACTIVE) != 0)
        {
            active_segments++;
            if (i + 1 != manifest->segment_count ||
                segment->size_class != 0 ||
                (segment->flags & II42_SEGMENT_FLAG_SEALED) != 0)
            {
                return II42_ERR_FORMAT;
            }
        }
        else if ((segment->flags & II42_SEGMENT_FLAG_SEALED) == 0)
        {
            return II42_ERR_FORMAT;
        }
        if (i > 0 &&
            manifest->segments[i - 1].max_sequence >=
            segment->min_sequence)
        {
            return II42_ERR_FORMAT;
        }

        if (ii42_block_ranges_overlap(
                segment->start_block,
                segment->block_count,
                manifest->term_directory_start_block,
                manifest->term_directory_block_count) ||
            ii42_block_ranges_overlap(
                segment->start_block,
                segment->block_count,
                manifest->neutral_fold_start_block,
                manifest->neutral_fold_block_count) ||
            ii42_block_ranges_overlap(
                segment->start_block,
                segment->block_count,
                manifest->impact_fold_start_block,
                manifest->impact_fold_block_count))
        {
            return II42_ERR_FORMAT;
        }

        for (j = 0; j < i; j++)
        {
            const ii42_segment_descriptor *other = &manifest->segments[j];

            if (other->segment_id == segment->segment_id ||
                ii42_block_ranges_overlap(
                    other->start_block,
                    other->block_count,
                    segment->start_block,
                    segment->block_count))
            {
                return II42_ERR_FORMAT;
            }
        }
    }
    if (active_segments > 1)
    {
        return II42_ERR_FORMAT;
    }
    if (manifest->segment_count > 0 &&
        manifest->segments[manifest->segment_count - 1].max_sequence !=
        manifest->max_sequence)
    {
        return II42_ERR_FORMAT;
    }

    return II42_OK;
}

ii42_status
ii42_segment_manifest_serialized_size(
    const ii42_segment_manifest *manifest,
    size_t *size_out
)
{
    size_t descriptor_bytes;
    size_t frequency_bytes;
    size_t total_size;
    ii42_status status;

    if (size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *size_out = 0;
    status = ii42_segment_manifest_validate(manifest);
    if (status != II42_OK)
    {
        return status;
    }
    if (!ii42_checked_mul_size(
            manifest->segment_count,
            II42_SEGMENT_DESCRIPTOR_SIZE,
            &descriptor_bytes) ||
        !ii42_checked_mul_size(
            manifest->vocab_size,
            sizeof(uint32_t),
            &frequency_bytes) ||
        !ii42_checked_add_size(
            II42_SEGMENT_MANIFEST_HEADER_SIZE,
            descriptor_bytes,
            &total_size) ||
        !ii42_checked_add_size(
            total_size,
            frequency_bytes,
            &total_size))
    {
        return II42_ERR_RANGE;
    }

    *size_out = total_size;
    return II42_OK;
}

static void
ii42_serialize_descriptor(
    uint8_t *bytes,
    const ii42_segment_descriptor *segment
)
{
    ii42_write_u64_le(bytes + 0, segment->segment_id);
    ii42_write_u64_le(bytes + 8, segment->min_sequence);
    ii42_write_u64_le(bytes + 16, segment->max_sequence);
    ii42_write_u64_le(bytes + 24, segment->posting_count);
    ii42_write_u64_le(bytes + 32, segment->retirement_count);
    ii42_write_u64_le(bytes + 40, segment->document_count);
    ii42_write_u64_le(bytes + 48, segment->total_document_length);
    ii42_write_u64_le(bytes + 56, segment->first_document_slot);
    ii42_write_u64_le(bytes + 64, segment->document_slot_count);
    ii42_write_u64_le(bytes + 72, segment->payload_checksum);
    ii42_write_u32_le(bytes + 80, segment->start_block);
    ii42_write_u32_le(bytes + 84, segment->block_count);
    ii42_write_u32_le(bytes + 88, segment->size_class);
    ii42_write_u32_le(bytes + 92, segment->flags);
    ii42_write_u64_le(bytes + 96, segment->payload_bytes);
}

ii42_status
ii42_segment_manifest_serialize(
    const ii42_segment_manifest *manifest,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    uint8_t *bytes;
    size_t total_size;
    size_t segment_offset = II42_SEGMENT_MANIFEST_HEADER_SIZE;
    size_t frequency_offset;
    uint32_t i;
    ii42_status status;

    if (bytes_out == NULL || size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    status = ii42_segment_manifest_serialized_size(manifest, &total_size);
    if (status != II42_OK)
    {
        return status;
    }

    bytes = calloc(total_size, 1);
    if (bytes == NULL)
    {
        return II42_ERR_NOMEM;
    }
    frequency_offset =
        segment_offset +
        (size_t) manifest->segment_count * II42_SEGMENT_DESCRIPTOR_SIZE;

    ii42_write_u32_le(bytes + 0, II42_SEGMENT_MANIFEST_MAGIC);
    ii42_write_u16_le(bytes + 4, II42_SEGMENT_MANIFEST_VERSION);
    ii42_write_u16_le(bytes + 6, II42_SEGMENT_MANIFEST_HEADER_SIZE);
    ii42_write_u16_le(bytes + 8, II42_SEGMENT_DESCRIPTOR_SIZE);
    ii42_write_u32_le(bytes + 12, manifest->flags);
    ii42_write_u64_le(bytes + 16, manifest->manifest_id);
    ii42_write_u64_le(bytes + 24, manifest->parent_manifest_id);
    ii42_write_u64_le(bytes + 32, manifest->max_sequence);
    ii42_write_u64_le(bytes + 40, manifest->statistics_epoch);
    ii42_write_u64_le(bytes + 48, manifest->visible_document_count);
    ii42_write_u64_le(bytes + 56, manifest->total_document_length);
    ii42_write_u64_le(bytes + 64, manifest->reclaim_before_sequence);
    ii42_write_u64_le(bytes + 72, manifest->neutral_fold_coverage);
    ii42_write_u64_le(bytes + 80, manifest->impact_fold_coverage);
    ii42_write_u64_le(bytes + 88, manifest->impact_statistics_epoch);
    ii42_write_u32_le(bytes + 96, manifest->vocab_size);
    ii42_write_u32_le(bytes + 100, manifest->segment_count);
    ii42_write_u32_le(
        bytes + 104,
        manifest->term_directory_start_block
    );
    ii42_write_u32_le(
        bytes + 108,
        manifest->term_directory_block_count
    );
    ii42_write_u32_le(bytes + 112, manifest->neutral_fold_start_block);
    ii42_write_u32_le(bytes + 116, manifest->neutral_fold_block_count);
    ii42_write_u32_le(bytes + 120, manifest->impact_fold_start_block);
    ii42_write_u32_le(bytes + 124, manifest->impact_fold_block_count);
    ii42_write_u64_le(bytes + 128, frequency_offset);
    ii42_write_u64_le(bytes + 136, segment_offset);
    ii42_write_u64_le(bytes + 144, total_size);
    memcpy(
        bytes + 152,
        manifest->contract_hash,
        sizeof(manifest->contract_hash)
    );
    ii42_write_u64_le(bytes + 184, manifest->document_slot_count);

    for (i = 0; i < manifest->segment_count; i++)
    {
        ii42_serialize_descriptor(
            bytes + segment_offset +
                (size_t) i * II42_SEGMENT_DESCRIPTOR_SIZE,
            &manifest->segments[i]
        );
    }
    for (i = 0; i < manifest->vocab_size; i++)
    {
        ii42_write_u32_le(
            bytes + frequency_offset + (size_t) i * sizeof(uint32_t),
            manifest->doc_frequencies[i]
        );
    }
    ii42_write_u64_le(
        bytes + II42_SEGMENT_CHECKSUM_OFFSET,
        ii42_manifest_checksum(bytes, total_size)
    );

    *bytes_out = bytes;
    *size_out = total_size;
    return II42_OK;
}

static void
ii42_deserialize_descriptor(
    const uint8_t *bytes,
    ii42_segment_descriptor *segment
)
{
    segment->segment_id = ii42_read_u64_le(bytes + 0);
    segment->min_sequence = ii42_read_u64_le(bytes + 8);
    segment->max_sequence = ii42_read_u64_le(bytes + 16);
    segment->posting_count = ii42_read_u64_le(bytes + 24);
    segment->retirement_count = ii42_read_u64_le(bytes + 32);
    segment->document_count = ii42_read_u64_le(bytes + 40);
    segment->total_document_length = ii42_read_u64_le(bytes + 48);
    segment->first_document_slot = ii42_read_u64_le(bytes + 56);
    segment->document_slot_count = ii42_read_u64_le(bytes + 64);
    segment->payload_checksum = ii42_read_u64_le(bytes + 72);
    segment->start_block = ii42_read_u32_le(bytes + 80);
    segment->block_count = ii42_read_u32_le(bytes + 84);
    segment->size_class = ii42_read_u32_le(bytes + 88);
    segment->flags = ii42_read_u32_le(bytes + 92);
    segment->payload_bytes = ii42_read_u64_le(bytes + 96);
}

ii42_status
ii42_segment_manifest_deserialize(
    const uint8_t *bytes,
    size_t size,
    ii42_segment_manifest *manifest_out
)
{
    ii42_segment_manifest manifest;
    uint64_t expected_checksum;
    uint64_t total_size;
    uint64_t frequency_offset;
    uint64_t segment_offset;
    size_t expected_frequency_offset;
    uint32_t i;
    ii42_status status;

    if (bytes == NULL || manifest_out == NULL ||
        size < II42_SEGMENT_MANIFEST_HEADER_SIZE)
    {
        return II42_ERR_INVALID;
    }
    if (ii42_read_u32_le(bytes + 0) != II42_SEGMENT_MANIFEST_MAGIC ||
        ii42_read_u16_le(bytes + 4) != II42_SEGMENT_MANIFEST_VERSION ||
        ii42_read_u16_le(bytes + 6) !=
            II42_SEGMENT_MANIFEST_HEADER_SIZE ||
        ii42_read_u16_le(bytes + 8) != II42_SEGMENT_DESCRIPTOR_SIZE)
    {
        return II42_ERR_FORMAT;
    }

    total_size = ii42_read_u64_le(bytes + 144);
    segment_offset = ii42_read_u64_le(bytes + 136);
    frequency_offset = ii42_read_u64_le(bytes + 128);
    expected_checksum =
        ii42_read_u64_le(bytes + II42_SEGMENT_CHECKSUM_OFFSET);
    if (total_size != size ||
        segment_offset != II42_SEGMENT_MANIFEST_HEADER_SIZE ||
        expected_checksum != ii42_manifest_checksum(bytes, size))
    {
        return II42_ERR_FORMAT;
    }

    ii42_segment_manifest_init(&manifest);
    manifest.flags = ii42_read_u32_le(bytes + 12);
    manifest.manifest_id = ii42_read_u64_le(bytes + 16);
    manifest.parent_manifest_id = ii42_read_u64_le(bytes + 24);
    manifest.max_sequence = ii42_read_u64_le(bytes + 32);
    manifest.statistics_epoch = ii42_read_u64_le(bytes + 40);
    manifest.visible_document_count = ii42_read_u64_le(bytes + 48);
    manifest.document_slot_count = ii42_read_u64_le(bytes + 184);
    manifest.total_document_length = ii42_read_u64_le(bytes + 56);
    manifest.reclaim_before_sequence = ii42_read_u64_le(bytes + 64);
    manifest.neutral_fold_coverage = ii42_read_u64_le(bytes + 72);
    manifest.impact_fold_coverage = ii42_read_u64_le(bytes + 80);
    manifest.impact_statistics_epoch = ii42_read_u64_le(bytes + 88);
    manifest.vocab_size = ii42_read_u32_le(bytes + 96);
    manifest.segment_count = ii42_read_u32_le(bytes + 100);
    manifest.term_directory_start_block = ii42_read_u32_le(bytes + 104);
    manifest.term_directory_block_count = ii42_read_u32_le(bytes + 108);
    manifest.neutral_fold_start_block = ii42_read_u32_le(bytes + 112);
    manifest.neutral_fold_block_count = ii42_read_u32_le(bytes + 116);
    manifest.impact_fold_start_block = ii42_read_u32_le(bytes + 120);
    manifest.impact_fold_block_count = ii42_read_u32_le(bytes + 124);
    memcpy(
        manifest.contract_hash,
        bytes + 152,
        sizeof(manifest.contract_hash)
    );

    if (manifest.segment_count > II42_SEGMENT_MANIFEST_MAX_SEGMENTS ||
        (size_t) manifest.segment_count >
            (SIZE_MAX - II42_SEGMENT_MANIFEST_HEADER_SIZE) /
            II42_SEGMENT_DESCRIPTOR_SIZE)
    {
        return II42_ERR_FORMAT;
    }
    expected_frequency_offset =
        II42_SEGMENT_MANIFEST_HEADER_SIZE +
        (size_t) manifest.segment_count * II42_SEGMENT_DESCRIPTOR_SIZE;
    if (frequency_offset != expected_frequency_offset ||
        manifest.vocab_size >
            (size - expected_frequency_offset) / sizeof(uint32_t) ||
        expected_frequency_offset +
            (size_t) manifest.vocab_size * sizeof(uint32_t) != size)
    {
        return II42_ERR_FORMAT;
    }

    if (manifest.segment_count > 0)
    {
        manifest.segments = calloc(
            manifest.segment_count,
            sizeof(*manifest.segments)
        );
        if (manifest.segments == NULL)
        {
            return II42_ERR_NOMEM;
        }
    }
    if (manifest.vocab_size > 0)
    {
        manifest.doc_frequencies = calloc(
            manifest.vocab_size,
            sizeof(*manifest.doc_frequencies)
        );
        if (manifest.doc_frequencies == NULL)
        {
            ii42_segment_manifest_free(&manifest);
            return II42_ERR_NOMEM;
        }
    }

    for (i = 0; i < manifest.segment_count; i++)
    {
        ii42_deserialize_descriptor(
            bytes + II42_SEGMENT_MANIFEST_HEADER_SIZE +
                (size_t) i * II42_SEGMENT_DESCRIPTOR_SIZE,
            &manifest.segments[i]
        );
    }
    for (i = 0; i < manifest.vocab_size; i++)
    {
        manifest.doc_frequencies[i] = ii42_read_u32_le(
            bytes + expected_frequency_offset +
                (size_t) i * sizeof(uint32_t)
        );
    }

    status = ii42_segment_manifest_validate(&manifest);
    if (status != II42_OK)
    {
        ii42_segment_manifest_free(&manifest);
        return status;
    }

    ii42_segment_manifest_free(manifest_out);
    *manifest_out = manifest;
    return II42_OK;
}

void
ii42_term_directory_init(ii42_term_directory *directory)
{
    if (directory != NULL)
    {
        memset(directory, 0, sizeof(*directory));
    }
}

void
ii42_term_directory_free(ii42_term_directory *directory)
{
    if (directory == NULL)
    {
        return;
    }
    free(directory->term_offsets);
    free(directory->extents);
    memset(directory, 0, sizeof(*directory));
}

ii42_status
ii42_term_directory_validate(
    const ii42_term_directory *directory,
    const ii42_segment_manifest *manifest
)
{
    uint32_t term_id;
    uint32_t extent_index;

    if (directory == NULL || manifest == NULL)
    {
        return II42_ERR_INVALID;
    }
    if (ii42_segment_manifest_validate(manifest) != II42_OK ||
        directory->vocab_size != manifest->vocab_size ||
        directory->term_offsets == NULL ||
        (directory->extent_count > 0 && directory->extents == NULL) ||
        directory->term_offsets[0] != 0 ||
        directory->term_offsets[directory->vocab_size] !=
            directory->extent_count)
    {
        return II42_ERR_FORMAT;
    }

    for (term_id = 0; term_id < directory->vocab_size; term_id++)
    {
        uint64_t start = directory->term_offsets[term_id];
        uint64_t end = directory->term_offsets[term_id + 1];
        uint32_t previous_segment_index = 0;
        uint64_t previous_posting_offset = 0;
        bool has_previous = false;

        if (end < start || end > directory->extent_count ||
            end - start > II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM)
        {
            return II42_ERR_FORMAT;
        }
        for (extent_index = (uint32_t) start;
             extent_index < (uint32_t) end;
             extent_index++)
        {
            const ii42_term_extent_descriptor *extent =
                &directory->extents[extent_index];
            const ii42_segment_descriptor *segment;

            if (extent->segment_index >= manifest->segment_count ||
                (extent->kind != II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
                 extent->kind != II42_POSTING_EXTENT_SEMANTIC_IMPACT &&
                 extent->kind != II42_POSTING_EXTENT_LEXICAL_IMPACT) ||
                extent->posting_count == 0)
            {
                return II42_ERR_FORMAT;
            }
            segment = &manifest->segments[extent->segment_index];
            if (extent->posting_offset > segment->posting_count ||
                extent->posting_count >
                    segment->posting_count - extent->posting_offset ||
                (extent->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
                 (segment->flags & II42_SEGMENT_FLAG_LEXICAL) == 0) ||
                (extent->kind == II42_POSTING_EXTENT_SEMANTIC_IMPACT &&
                 (segment->flags & II42_SEGMENT_FLAG_SEMANTIC) == 0) ||
                (extent->kind == II42_POSTING_EXTENT_LEXICAL_IMPACT &&
                 (segment->flags & II42_SEGMENT_FLAG_LEXICAL) == 0) ||
                (has_previous &&
                 (extent->segment_index < previous_segment_index ||
                  (extent->segment_index == previous_segment_index &&
                   extent->posting_offset <= previous_posting_offset))))
            {
                return II42_ERR_FORMAT;
            }
            previous_segment_index = extent->segment_index;
            previous_posting_offset = extent->posting_offset;
            has_previous = true;
        }
    }
    return II42_OK;
}

ii42_status
ii42_term_directory_serialized_size(
    const ii42_term_directory *directory,
    const ii42_segment_manifest *manifest,
    size_t *size_out
)
{
    size_t offset_bytes;
    size_t extent_bytes;
    size_t total_size;
    ii42_status status;

    if (size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *size_out = 0;
    status = ii42_term_directory_validate(directory, manifest);
    if (status != II42_OK)
    {
        return status;
    }
    if (!ii42_checked_mul_size(
            (size_t) directory->vocab_size + 1,
            sizeof(uint64_t),
            &offset_bytes) ||
        !ii42_checked_mul_size(
            directory->extent_count,
            II42_TERM_EXTENT_DESCRIPTOR_SIZE,
            &extent_bytes) ||
        !ii42_checked_add_size(
            II42_TERM_DIRECTORY_HEADER_SIZE,
            offset_bytes,
            &total_size) ||
        !ii42_checked_add_size(total_size, extent_bytes, &total_size))
    {
        return II42_ERR_RANGE;
    }
    *size_out = total_size;
    return II42_OK;
}

ii42_status
ii42_term_directory_serialize(
    const ii42_term_directory *directory,
    const ii42_segment_manifest *manifest,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    uint8_t *bytes;
    size_t total_size;
    size_t offsets_offset = II42_TERM_DIRECTORY_HEADER_SIZE;
    size_t extents_offset;
    uint32_t i;
    ii42_status status;

    if (bytes_out == NULL || size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    status = ii42_term_directory_serialized_size(
        directory,
        manifest,
        &total_size
    );
    if (status != II42_OK)
    {
        return status;
    }
    extents_offset =
        offsets_offset +
        ((size_t) directory->vocab_size + 1) * sizeof(uint64_t);

    bytes = calloc(total_size, 1);
    if (bytes == NULL)
    {
        return II42_ERR_NOMEM;
    }
    ii42_write_u32_le(bytes + 0, II42_TERM_DIRECTORY_MAGIC);
    ii42_write_u16_le(bytes + 4, II42_TERM_DIRECTORY_VERSION);
    ii42_write_u16_le(bytes + 6, II42_TERM_DIRECTORY_HEADER_SIZE);
    ii42_write_u16_le(bytes + 8, II42_TERM_EXTENT_DESCRIPTOR_SIZE);
    ii42_write_u32_le(bytes + 12, directory->vocab_size);
    ii42_write_u32_le(bytes + 16, directory->extent_count);
    ii42_write_u32_le(
        bytes + 20,
        II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM
    );
    ii42_write_u64_le(bytes + 24, offsets_offset);
    ii42_write_u64_le(bytes + 32, extents_offset);
    ii42_write_u64_le(bytes + 40, total_size);

    for (i = 0; i <= directory->vocab_size; i++)
    {
        ii42_write_u64_le(
            bytes + offsets_offset + (size_t) i * sizeof(uint64_t),
            directory->term_offsets[i]
        );
    }
    for (i = 0; i < directory->extent_count; i++)
    {
        uint8_t *extent_bytes =
            bytes + extents_offset +
            (size_t) i * II42_TERM_EXTENT_DESCRIPTOR_SIZE;

        ii42_write_u32_le(
            extent_bytes + 0,
            directory->extents[i].segment_index
        );
        ii42_write_u32_le(
            extent_bytes + 4,
            (uint32_t) directory->extents[i].kind
        );
        ii42_write_u64_le(
            extent_bytes + 8,
            directory->extents[i].posting_offset
        );
        ii42_write_u64_le(
            extent_bytes + 16,
            directory->extents[i].posting_count
        );
    }
    ii42_write_u64_le(
        bytes + II42_TERM_DIRECTORY_CHECKSUM_OFFSET,
        ii42_checksum_with_zero_range(
            bytes,
            total_size,
            II42_TERM_DIRECTORY_CHECKSUM_OFFSET,
            sizeof(uint64_t)
        )
    );

    *bytes_out = bytes;
    *size_out = total_size;
    return II42_OK;
}

ii42_status
ii42_term_directory_deserialize(
    const uint8_t *bytes,
    size_t size,
    const ii42_segment_manifest *manifest,
    ii42_term_directory *directory_out
)
{
    ii42_term_directory directory;
    uint64_t offsets_offset;
    uint64_t extents_offset;
    uint64_t total_size;
    uint64_t expected_extents_offset;
    uint64_t checksum;
    uint32_t i;
    ii42_status status;

    if (bytes == NULL || manifest == NULL || directory_out == NULL ||
        size < II42_TERM_DIRECTORY_HEADER_SIZE)
    {
        return II42_ERR_INVALID;
    }
    if (ii42_read_u32_le(bytes + 0) != II42_TERM_DIRECTORY_MAGIC ||
        ii42_read_u16_le(bytes + 4) != II42_TERM_DIRECTORY_VERSION ||
        ii42_read_u16_le(bytes + 6) != II42_TERM_DIRECTORY_HEADER_SIZE ||
        ii42_read_u16_le(bytes + 8) != II42_TERM_EXTENT_DESCRIPTOR_SIZE ||
        ii42_read_u32_le(bytes + 20) !=
            II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM)
    {
        return II42_ERR_FORMAT;
    }

    ii42_term_directory_init(&directory);
    directory.vocab_size = ii42_read_u32_le(bytes + 12);
    directory.extent_count = ii42_read_u32_le(bytes + 16);
    offsets_offset = ii42_read_u64_le(bytes + 24);
    extents_offset = ii42_read_u64_le(bytes + 32);
    total_size = ii42_read_u64_le(bytes + 40);
    checksum = ii42_read_u64_le(
        bytes + II42_TERM_DIRECTORY_CHECKSUM_OFFSET
    );
    if (directory.vocab_size != manifest->vocab_size ||
        total_size != size ||
        offsets_offset != II42_TERM_DIRECTORY_HEADER_SIZE ||
        checksum != ii42_checksum_with_zero_range(
            bytes,
            size,
            II42_TERM_DIRECTORY_CHECKSUM_OFFSET,
            sizeof(uint64_t)))
    {
        return II42_ERR_FORMAT;
    }
    if ((uint64_t) directory.vocab_size + 1 >
        (UINT64_MAX - offsets_offset) / sizeof(uint64_t))
    {
        return II42_ERR_FORMAT;
    }
    expected_extents_offset =
        offsets_offset +
        ((uint64_t) directory.vocab_size + 1) * sizeof(uint64_t);
    if (extents_offset != expected_extents_offset ||
        extents_offset > size ||
        directory.extent_count >
            (size - (size_t) extents_offset) /
            II42_TERM_EXTENT_DESCRIPTOR_SIZE ||
        extents_offset +
            (uint64_t) directory.extent_count *
            II42_TERM_EXTENT_DESCRIPTOR_SIZE != size)
    {
        return II42_ERR_FORMAT;
    }

    directory.term_offsets = calloc(
        (size_t) directory.vocab_size + 1,
        sizeof(*directory.term_offsets)
    );
    if (directory.term_offsets == NULL)
    {
        return II42_ERR_NOMEM;
    }
    if (directory.extent_count > 0)
    {
        directory.extents = calloc(
            directory.extent_count,
            sizeof(*directory.extents)
        );
        if (directory.extents == NULL)
        {
            ii42_term_directory_free(&directory);
            return II42_ERR_NOMEM;
        }
    }

    for (i = 0; i <= directory.vocab_size; i++)
    {
        directory.term_offsets[i] = ii42_read_u64_le(
            bytes + (size_t) offsets_offset +
                (size_t) i * sizeof(uint64_t)
        );
    }
    for (i = 0; i < directory.extent_count; i++)
    {
        const uint8_t *extent_bytes =
            bytes + (size_t) extents_offset +
            (size_t) i * II42_TERM_EXTENT_DESCRIPTOR_SIZE;

        directory.extents[i].segment_index =
            ii42_read_u32_le(extent_bytes + 0);
        directory.extents[i].kind =
            (ii42_posting_extent_kind) ii42_read_u32_le(
                extent_bytes + 4
            );
        directory.extents[i].posting_offset =
            ii42_read_u64_le(extent_bytes + 8);
        directory.extents[i].posting_count =
            ii42_read_u64_le(extent_bytes + 16);
    }

    status = ii42_term_directory_validate(&directory, manifest);
    if (status != II42_OK)
    {
        ii42_term_directory_free(&directory);
        return status;
    }

    ii42_term_directory_free(directory_out);
    *directory_out = directory;
    return II42_OK;
}

static bool
ii42_one_or_zero_bits(uint16_t value)
{
    return value == 0 || (value & (uint16_t) (value - 1)) == 0;
}

ii42_status
ii42_document_version_records_validate(
    const ii42_segment_manifest *manifest,
    const ii42_segment_descriptor *segment,
    const ii42_document_version_record *versions,
    size_t version_count,
    const ii42_document_retirement_record *retirements,
    size_t retirement_count
)
{
    size_t i;

    if (manifest == NULL || segment == NULL ||
        (version_count > 0 && versions == NULL) ||
        (retirement_count > 0 && retirements == NULL))
    {
        return II42_ERR_INVALID;
    }
    if (version_count != segment->document_count ||
        retirement_count != segment->retirement_count ||
        version_count > manifest->document_slot_count ||
        retirement_count > manifest->document_slot_count)
    {
        return II42_ERR_FORMAT;
    }

    for (i = 0; i < version_count; i++)
    {
        const ii42_document_version_record *record = &versions[i];
        uint16_t semantic_flags =
            record->flags &
            (II42_DOCUMENT_VERSION_FLAG_SEMANTIC_PENDING |
             II42_DOCUMENT_VERSION_FLAG_SEMANTIC_COMPLETE |
             II42_DOCUMENT_VERSION_FLAG_SEMANTIC_QUARANTINED);

        if (record->document_slot >= manifest->document_slot_count ||
            record->born_sequence < segment->min_sequence ||
            record->born_sequence > segment->max_sequence ||
            record->heap_offset == 0 ||
            (record->flags & ~II42_DOCUMENT_VERSION_KNOWN_FLAGS) != 0 ||
            !ii42_one_or_zero_bits(semantic_flags) ||
            (((record->flags &
               II42_DOCUMENT_VERSION_FLAG_FROZEN_XID) != 0) !=
             (record->record_xid == 0)) ||
            (i > 0 &&
             versions[i - 1].document_slot >= record->document_slot))
        {
            return II42_ERR_FORMAT;
        }
    }

    for (i = 0; i < retirement_count; i++)
    {
        const ii42_document_retirement_record *record = &retirements[i];

        if (record->document_slot >= manifest->document_slot_count ||
            record->retirement_sequence < segment->min_sequence ||
            record->retirement_sequence > segment->max_sequence ||
            record->reserved != 0 ||
            (record->flags & ~II42_DOCUMENT_RETIREMENT_KNOWN_FLAGS) != 0 ||
            (((record->flags &
               II42_DOCUMENT_RETIREMENT_FLAG_FROZEN_XID) != 0) !=
             (record->record_xid == 0)) ||
            (i > 0 &&
             retirements[i - 1].document_slot >=
                record->document_slot))
        {
            return II42_ERR_FORMAT;
        }
    }

    return II42_OK;
}

void
ii42_segment_read_view_init(ii42_segment_read_view *view)
{
    if (view != NULL)
    {
        memset(view, 0, sizeof(*view));
    }
}

void
ii42_segment_read_view_free(ii42_segment_read_view *view)
{
    if (view == NULL)
    {
        return;
    }
    free(view->terms);
    free(view->extents);
    memset(view, 0, sizeof(*view));
}

static ii42_status
ii42_segment_payload_validate(
    const ii42_index *global_index,
    const ii42_segment_descriptor *descriptor,
    const ii42_segment_payload_view *payload
)
{
    if (global_index == NULL || descriptor == NULL || payload == NULL ||
        payload->segment_id != descriptor->segment_id ||
        payload->posting_count != descriptor->posting_count ||
        descriptor->document_slot_count > UINT32_MAX ||
        payload->local_document_count !=
            (uint32_t) descriptor->document_slot_count ||
        (payload->posting_count > 0 && payload->indices == NULL) ||
        (payload->posting_count > 0 &&
         payload->data == NULL &&
         payload->term_frequencies == NULL))
    {
        return II42_ERR_FORMAT;
    }
    if (payload->document_id_map == NULL)
    {
        if (descriptor->first_document_slot > UINT32_MAX ||
            payload->document_id_base !=
                (uint32_t) descriptor->first_document_slot ||
            (uint64_t) payload->document_id_base +
                payload->local_document_count >
                global_index->num_docs)
        {
            return II42_ERR_FORMAT;
        }
    }
    return II42_OK;
}

ii42_status
ii42_segment_read_view_build(
    const ii42_index *global_index,
    const ii42_segment_manifest *manifest,
    const ii42_term_directory *directory,
    const ii42_segment_payload_view *payloads,
    size_t payload_count,
    ii42_segment_read_view *view_out
)
{
    ii42_segment_read_view view;
    uint64_t *next_posting_offsets = NULL;
    uint32_t term_id;
    uint32_t segment_index;
    ii42_status status;

    if (global_index == NULL || manifest == NULL || directory == NULL ||
        view_out == NULL ||
        (payload_count > 0 && payloads == NULL) ||
        payload_count != manifest->segment_count ||
        global_index->vocab_size != manifest->vocab_size ||
        global_index->num_docs != manifest->document_slot_count)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_term_directory_validate(directory, manifest);
    if (status != II42_OK)
    {
        return status;
    }

    ii42_segment_read_view_init(&view);
    view.vocab_size = directory->vocab_size;
    view.extent_count = directory->extent_count;
    if (view.vocab_size > 0)
    {
        view.terms = calloc(view.vocab_size, sizeof(*view.terms));
        if (view.terms == NULL)
        {
            return II42_ERR_NOMEM;
        }
    }
    if (view.extent_count > 0)
    {
        view.extents = calloc(view.extent_count, sizeof(*view.extents));
        if (view.extents == NULL)
        {
            ii42_segment_read_view_free(&view);
            return II42_ERR_NOMEM;
        }
    }
    if (manifest->segment_count > 0)
    {
        next_posting_offsets = calloc(
            manifest->segment_count,
            sizeof(*next_posting_offsets)
        );
        if (next_posting_offsets == NULL)
        {
            ii42_segment_read_view_free(&view);
            return II42_ERR_NOMEM;
        }
    }

    for (segment_index = 0;
         segment_index < manifest->segment_count;
         segment_index++)
    {
        status = ii42_segment_payload_validate(
            global_index,
            &manifest->segments[segment_index],
            &payloads[segment_index]
        );
        if (status != II42_OK)
        {
            free(next_posting_offsets);
            ii42_segment_read_view_free(&view);
            return status;
        }
    }

    for (term_id = 0; term_id < directory->vocab_size; term_id++)
    {
        uint64_t start = directory->term_offsets[term_id];
        uint64_t end = directory->term_offsets[term_id + 1];
        uint64_t extent_index;

        if (end > start)
        {
            view.terms[term_id].extents = &view.extents[start];
            view.terms[term_id].len = (size_t) (end - start);
        }
        for (extent_index = start; extent_index < end; extent_index++)
        {
            const ii42_term_extent_descriptor *descriptor =
                &directory->extents[extent_index];
            const ii42_segment_payload_view *payload =
                &payloads[descriptor->segment_index];
            ii42_posting_extent *extent = &view.extents[extent_index];

            if (descriptor->posting_offset !=
                next_posting_offsets[descriptor->segment_index])
            {
                free(next_posting_offsets);
                ii42_segment_read_view_free(&view);
                return II42_ERR_FORMAT;
            }
            extent->data = payload->data == NULL ? NULL :
                &payload->data[descriptor->posting_offset];
            extent->indices =
                &payload->indices[descriptor->posting_offset];
            extent->term_frequencies =
                payload->term_frequencies == NULL ? NULL :
                &payload->term_frequencies[descriptor->posting_offset];
            extent->document_id_map = payload->document_id_map;
            extent->len = descriptor->posting_count;
            extent->document_id_base = payload->document_id_base;
            extent->local_document_count =
                payload->local_document_count;
            extent->kind = descriptor->kind;

            if ((extent->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
                 extent->term_frequencies == NULL) ||
                (extent->kind != II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
                 extent->data == NULL))
            {
                free(next_posting_offsets);
                ii42_segment_read_view_free(&view);
                return II42_ERR_FORMAT;
            }
            status = ii42_posting_extent_validate_layout(
                global_index,
                extent
            );
            if (status != II42_OK)
            {
                free(next_posting_offsets);
                ii42_segment_read_view_free(&view);
                return status;
            }
            next_posting_offsets[descriptor->segment_index] +=
                descriptor->posting_count;
        }
    }

    for (segment_index = 0;
         segment_index < manifest->segment_count;
         segment_index++)
    {
        if (next_posting_offsets[segment_index] !=
            payloads[segment_index].posting_count)
        {
            free(next_posting_offsets);
            ii42_segment_read_view_free(&view);
            return II42_ERR_FORMAT;
        }
    }

    free(next_posting_offsets);
    ii42_segment_read_view_free(view_out);
    *view_out = view;
    return II42_OK;
}
