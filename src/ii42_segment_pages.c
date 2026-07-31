#include "postgres.h"

#include "access/generic_xlog.h"
#include "access/xlog.h"
#include "access/xloginsert.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/bufpage.h"
#include "storage/indexfsm.h"
#include "storage/lmgr.h"
#include "utils/memutils.h"
#include "utils/rel.h"

#include "ii42_core.h"
#include "ii42_block_ranges.h"
#include "ii42_document_cow.h"
#include "ii42_lexicon_cow.h"
#include "ii42_segment_pages.h"
#include "ii42_segments.h"
#include "ii42_term_cow.h"

#define II42_RECYCLABLE_PAGE_MAGIC UINT64_C(0x4949343246524545)
#define II42_RECYCLABLE_PAGE_VERSION UINT32_C(1)

typedef struct ii42_recyclable_page_marker
{
    uint64 magic;
    uint64 owner_manifest_id;
    uint32 block_number;
    uint32 version;
    uint64 checksum;
} ii42_recyclable_page_marker;

StaticAssertDecl(
    sizeof(ii42_recyclable_page_marker) == 32,
    "ii42 recyclable page marker must remain fixed-width"
);

static void ii42_segment_pages_report_codec_error(
    const char *object_name,
    ii42_status status
);

static Size
ii42_segment_page_content_bytes(void)
{
    return BLCKSZ - MAXALIGN(SizeOfPageHeaderData);
}

static Size
ii42_segment_page_payload_capacity(void)
{
    return ii42_segment_page_content_bytes() -
        II42_SEGMENT_PAGE_HEADER_SIZE;
}

static Size
ii42_l0_page_payload_capacity(void)
{
    return ii42_segment_page_content_bytes() -
        II42_ACTIVE_L0_PAGE_HEADER_SIZE;
}

static void
ii42_segment_set_page_content_size(Page page, Size content_size)
{
    PageHeader page_header = (PageHeader) page;
    Size content_start = MAXALIGN(SizeOfPageHeaderData);
    Size content_end;

    if (content_size > BLCKSZ - content_start)
    {
        ereport(ERROR, (errmsg("ii42 segment page content is too large")));
    }
    content_end = content_start + content_size;
    if (content_end > page_header->pd_upper)
    {
        ereport(ERROR, (errmsg("ii42 segment page content overlaps storage")));
    }
    page_header->pd_lower = (LocationIndex) content_end;
}

static void
ii42_segment_mark_buffer_dirty_with_wal(
    Relation index_relation,
    Buffer buffer
)
{
    Assert(CritSectionCount > 0);
    MarkBufferDirty(buffer);
    if (RelationNeedsWAL(index_relation))
    {
        (void) log_newpage_buffer(buffer, false);
    }
}

static void
ii42_segment_recyclable_marker_init(
    ii42_recyclable_page_marker *marker,
    BlockNumber block_number,
    uint64 owner_manifest_id
)
{
    memset(marker, 0, sizeof(*marker));
    marker->magic = II42_RECYCLABLE_PAGE_MAGIC;
    marker->owner_manifest_id = owner_manifest_id;
    marker->block_number = block_number;
    marker->version = II42_RECYCLABLE_PAGE_VERSION;
    marker->checksum = ii42_segment_blob_checksum(
        (const uint8 *) marker,
        offsetof(ii42_recyclable_page_marker, checksum)
    );
}

static bool
ii42_segment_recyclable_marker_matches(
    Page page,
    BlockNumber block_number
)
{
    ii42_recyclable_page_marker marker;
    PageHeader page_header;
    Size content_end;

    if (page == NULL || PageIsNew(page))
    {
        return false;
    }
    page_header = (PageHeader) page;
    content_end = MAXALIGN(SizeOfPageHeaderData) + sizeof(marker);
    if (page_header->pd_lower != content_end)
    {
        return false;
    }
    memcpy(&marker, PageGetContents(page), sizeof(marker));
    return marker.magic == II42_RECYCLABLE_PAGE_MAGIC &&
        marker.owner_manifest_id != 0 &&
        marker.block_number == block_number &&
        marker.version == II42_RECYCLABLE_PAGE_VERSION &&
        marker.checksum == ii42_segment_blob_checksum(
            (const uint8 *) &marker,
            offsetof(ii42_recyclable_page_marker, checksum)
        );
}

static bool
ii42_segment_recyclable_block_matches(
    Relation index_relation,
    BlockNumber block_number
)
{
    Buffer buffer;
    bool matches;

    if (block_number == 0 ||
        block_number >= RelationGetNumberOfBlocks(index_relation))
    {
        return false;
    }
    buffer = ReadBufferExtended(
        index_relation,
        MAIN_FORKNUM,
        block_number,
        RBM_NORMAL,
        NULL
    );
    LockBuffer(buffer, BUFFER_LOCK_SHARE);
    matches = ii42_segment_recyclable_marker_matches(
        BufferGetPage(buffer),
        block_number
    );
    UnlockReleaseBuffer(buffer);
    return matches;
}

/* Caller serializes every II-42 FSM claim with the extension lock. */
static bool
ii42_segment_claim_fsm_range(
    Relation index_relation,
    uint32 page_count,
    BlockNumber *start_block_out
)
{
    BlockNumber first_block;
    BlockNumber left_block;
    BlockNumber right_block;
    BlockNumber relation_blocks;
    uint64 run_count;

    if (index_relation == NULL || page_count == 0 ||
        start_block_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 FSM range claim")));
    }
    relation_blocks = RelationGetNumberOfBlocks(index_relation);
    first_block = GetFreeIndexPage(index_relation);
    if (first_block == InvalidBlockNumber)
    {
        return false;
    }
    if (first_block == 0 || first_block >= relation_blocks ||
        !ii42_segment_recyclable_block_matches(
            index_relation,
            first_block))
    {
        RecordUsedIndexPage(index_relation, first_block);
        return false;
    }

    left_block = first_block;
    while (left_block > 1 &&
           (uint64) first_block - left_block + 1 < page_count &&
           ii42_segment_recyclable_block_matches(
               index_relation,
               left_block - 1))
    {
        left_block--;
    }
    right_block = first_block;
    run_count = (uint64) right_block - left_block + 1;
    while (run_count < page_count &&
           right_block + 1 < relation_blocks &&
           ii42_segment_recyclable_block_matches(
               index_relation,
               right_block + 1))
    {
        right_block++;
        run_count++;
    }
    if (run_count < page_count)
    {
        RecordFreeIndexPage(index_relation, first_block);
        return false;
    }

    for (uint32 offset = 0; offset < page_count; offset++)
    {
        RecordUsedIndexPage(index_relation, left_block + offset);
    }
    *start_block_out = left_block;
    return true;
}

void
ii42_segment_pages_publish_fsm_handoff(
    Relation index_relation,
    uint64 owner_manifest_id,
    const ii42_segment_cow_result *result
)
{
    BlockNumber relation_blocks;
    uint64 block_count = 0;
    volatile bool extension_locked = false;

    if (index_relation == NULL || owner_manifest_id == 0 || result == NULL ||
        result->fsm_handoff_range_count >
            II42_SEGMENT_MANIFEST_MAX_RETIRED_RANGES)
    {
        ereport(ERROR, (errmsg("invalid ii42 FSM handoff")));
    }
    if (result->fsm_handoff_range_count == 0)
    {
        if (result->fsm_handoff_block_count != 0)
        {
            ereport(ERROR, (errmsg("invalid empty ii42 FSM handoff")));
        }
        return;
    }

    relation_blocks = RelationGetNumberOfBlocks(index_relation);
    for (uint32 range_index = 0;
         range_index < result->fsm_handoff_range_count;
         range_index++)
    {
        const ii42_block_range *range =
            &result->fsm_handoff_ranges[range_index];

        if (range->start_block == 0 || range->block_count == 0 ||
            (uint64) range->start_block + range->block_count >
                relation_blocks ||
            (range_index > 0 &&
             (uint64) result->fsm_handoff_ranges[
                 range_index - 1
             ].start_block +
                 result->fsm_handoff_ranges[
                     range_index - 1
                 ].block_count >= range->start_block) ||
            UINT64_MAX - block_count < range->block_count)
        {
            ereport(ERROR, (errmsg("invalid ii42 FSM handoff range")));
        }
        block_count += range->block_count;
    }
    if (block_count != result->fsm_handoff_block_count)
    {
        ereport(ERROR, (errmsg("invalid ii42 FSM handoff block count")));
    }

    PG_TRY();
    {
        LockRelationForExtension(index_relation, ExclusiveLock);
        extension_locked = true;
        for (uint32 range_index = 0;
             range_index < result->fsm_handoff_range_count;
             range_index++)
        {
            const ii42_block_range *range =
                &result->fsm_handoff_ranges[range_index];

            for (uint32 offset = 0; offset < range->block_count; offset++)
            {
                BlockNumber block_number = range->start_block + offset;
                ii42_recyclable_page_marker marker;
                Buffer buffer = ReadBufferExtended(
                    index_relation,
                    MAIN_FORKNUM,
                    block_number,
                    RBM_NORMAL,
                    NULL
                );
                GenericXLogState *xlog_state;
                Page page;

                LockBuffer(buffer, BUFFER_LOCK_EXCLUSIVE);
                xlog_state = GenericXLogStart(index_relation);
                page = GenericXLogRegisterBuffer(
                    xlog_state,
                    buffer,
                    GENERIC_XLOG_FULL_IMAGE
                );
                PageInit(page, BLCKSZ, 0);
                ii42_segment_recyclable_marker_init(
                    &marker,
                    block_number,
                    owner_manifest_id
                );
                memcpy(PageGetContents(page), &marker, sizeof(marker));
                ii42_segment_set_page_content_size(page, sizeof(marker));
                (void) GenericXLogFinish(xlog_state);
                UnlockReleaseBuffer(buffer);
            }
        }

        /* Expose no page until every marker is WAL-logged. */
        for (uint32 range_index = 0;
             range_index < result->fsm_handoff_range_count;
             range_index++)
        {
            const ii42_block_range *range =
                &result->fsm_handoff_ranges[range_index];

            for (uint32 offset = 0; offset < range->block_count; offset++)
            {
                RecordFreeIndexPage(
                    index_relation,
                    range->start_block + offset
                );
            }
        }
        IndexFreeSpaceMapVacuum(index_relation);
    }
    PG_FINALLY();
    {
        if (extension_locked)
        {
            UnlockRelationForExtension(index_relation, ExclusiveLock);
        }
    }
    PG_END_TRY();
}

uint64
ii42_segment_pages_count_recyclable_markers(
    Relation index_relation,
    const ii42_segment_reachability_inventory *inventory
)
{
    ii42_block_range_allocator unreachable;
    uint64 marker_count = 0;
    ii42_status status;

    if (index_relation == NULL || inventory == NULL ||
        !inventory->blocks.finalized)
    {
        ereport(ERROR, (errmsg("invalid ii42 recyclable marker scan")));
    }
    ii42_block_range_allocator_init(&unreachable);
    status = ii42_block_range_allocator_build(
        &inventory->blocks,
        &unreachable
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "recyclable marker inventory",
            status
        );
    }
    PG_TRY();
    {
        for (size_t range_index = 0;
             range_index < unreachable.range_count;
             range_index++)
        {
            const ii42_block_range *range =
                &unreachable.ranges[range_index];

            for (uint32 offset = 0; offset < range->block_count; offset++)
            {
                if (ii42_segment_recyclable_block_matches(
                        index_relation,
                        range->start_block + offset))
                {
                    marker_count++;
                }
            }
        }
    }
    PG_FINALLY();
    {
        ii42_block_range_allocator_free(&unreachable);
    }
    PG_END_TRY();
    return marker_count;
}

static void
ii42_segment_page_ref_validate(
    const ii42_segment_object_ref *ref,
    BlockNumber relation_blocks
)
{
    uint32 expected_pages = 0;
    ii42_status status;

    if (ref == NULL || ref->object_bytes > MaxAllocSize)
    {
        ereport(ERROR, (errmsg("invalid ii42 segment page reference")));
    }
    status = ii42_segment_object_ref_validate(ref, relation_blocks);
    if (status != II42_OK)
    {
        ereport(ERROR, (errmsg("invalid ii42 segment page reference")));
    }
    status = ii42_segment_page_count_required(
        (size_t) ref->object_bytes,
        ii42_segment_page_content_bytes(),
        &expected_pages
    );
    if (status != II42_OK ||
        ref->page_count != expected_pages ||
        (uint64) ref->start_block + ref->page_count > relation_blocks)
    {
        ereport(ERROR, (errmsg("invalid ii42 segment page range")));
    }
}

void
ii42_segment_page_reuse_arena_init(
    ii42_segment_page_reuse_arena *arena
)
{
    if (arena != NULL)
    {
        memset(arena, 0, sizeof(*arena));
        ii42_block_range_allocator_init(&arena->allocator);
    }
}

void
ii42_segment_page_reuse_arena_free(
    ii42_segment_page_reuse_arena *arena
)
{
    if (arena == NULL)
    {
        return;
    }
    ii42_block_range_allocator_free(&arena->allocator);
    memset(arena, 0, sizeof(*arena));
}

ii42_status
ii42_segment_page_reuse_arena_build(
    const ii42_block_range_inventory *inventory,
    ii42_segment_page_reuse_arena *arena
)
{
    ii42_status status;

    if (inventory == NULL || arena == NULL ||
        arena->reader_fenced || arena->allocator.initialized)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_block_range_allocator_build(
        inventory,
        &arena->allocator
    );
    if (status != II42_OK)
    {
        return status;
    }
    arena->source_high_watermark =
        inventory->published_block_high_watermark;
    arena->reader_fenced = true;
    return II42_OK;
}

ii42_status
ii42_segment_page_reuse_arena_build_retired(
    const ii42_block_range *ranges,
    size_t range_count,
    uint32_t published_block_high_watermark,
    ii42_segment_page_reuse_arena *arena
)
{
    ii42_status status;

    if (ranges == NULL || range_count == 0 || arena == NULL ||
        arena->reader_fenced || arena->allocator.initialized)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_block_range_allocator_build_free(
        ranges,
        range_count,
        published_block_high_watermark,
        &arena->allocator
    );
    if (status != II42_OK)
    {
        return status;
    }
    arena->source_high_watermark = published_block_high_watermark;
    arena->reader_fenced = true;
    return II42_OK;
}

static void
ii42_segment_pages_write_internal(
    Relation index_relation,
    ii42_segment_object_kind object_kind,
    uint64 object_id,
    uint64 owner_manifest_id,
    const uint8 *object_bytes,
    Size object_size,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_object_ref *ref_out
)
{
    ii42_segment_object_ref ref;
    ii42_segment_page_header first_header;
    uint8 first_header_bytes[II42_SEGMENT_PAGE_HEADER_SIZE];
    uint32 page_count = 0;
    Size payload_capacity;
    Size consumed = 0;
    volatile bool extension_locked = false;
    bool reuse_range = false;
    uint32 reuse_high_watermark = 0;
    ii42_status status;

    if (index_relation == NULL || object_bytes == NULL ||
        object_size == 0 || object_size > MaxAllocSize ||
        ref_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 segment page write")));
    }
    status = ii42_segment_page_count_required(
        object_size,
        ii42_segment_page_content_bytes(),
        &page_count
    );
    if (status != II42_OK)
    {
        ereport(
            ERROR,
            (errmsg(
                "failed to size ii42 segment page chain: %s",
                ii42_strerror(status)
            ))
        );
    }

    memset(&ref, 0, sizeof(ref));
    ref.object_kind = object_kind;
    ref.page_count = page_count;
    ref.object_id = object_id;
    ref.owner_manifest_id = owner_manifest_id;
    ref.object_bytes = object_size;
    ref.object_checksum = ii42_segment_blob_checksum(
        object_bytes,
        object_size
    );
    payload_capacity = ii42_segment_page_payload_capacity();
    memset(&first_header, 0, sizeof(first_header));
    first_header.object_kind = object_kind;
    first_header.object_id = object_id;
    first_header.owner_manifest_id = owner_manifest_id;
    first_header.object_bytes = object_size;
    first_header.object_checksum = ref.object_checksum;
    first_header.page_count = page_count;
    first_header.used_bytes = (uint32) Min(
        object_size,
        payload_capacity
    );
    status = ii42_segment_page_header_serialize(
        &first_header,
        ii42_segment_page_content_bytes(),
        first_header_bytes,
        sizeof(first_header_bytes)
    );
    if (status != II42_OK)
    {
        ereport(
            ERROR,
            (errmsg(
                "invalid ii42 segment page object: %s",
                ii42_strerror(status)
            ))
        );
    }

    PG_TRY();
    {
        if (reuse_arena != NULL && reuse_arena->reader_fenced)
        {
            reuse_range =
                ii42_block_range_allocator_allocate_best_fit(
                    &reuse_arena->allocator,
                    page_count,
                    &ref.start_block
                );
            if (reuse_range)
            {
                reuse_high_watermark =
                    reuse_arena->source_high_watermark;
            }
        }
        if (!reuse_range)
        {
            LockRelationForExtension(index_relation, ExclusiveLock);
            extension_locked = true;
            reuse_range = ii42_segment_claim_fsm_range(
                index_relation,
                page_count,
                &ref.start_block
            );
            if (reuse_range)
            {
                reuse_high_watermark =
                    RelationGetNumberOfBlocks(index_relation);
            }
            else
            {
                ref.start_block =
                    RelationGetNumberOfBlocks(index_relation);
            }
        }
        if (ref.start_block == 0 ||
            (uint64) ref.start_block + page_count > InvalidBlockNumber ||
            (reuse_range &&
             ((uint64) ref.start_block + page_count >
                  reuse_high_watermark ||
              reuse_high_watermark >
                  RelationGetNumberOfBlocks(index_relation))))
        {
            ereport(ERROR, (errmsg("ii42 segment page range is invalid")));
        }

        for (uint32 ordinal = 0; ordinal < page_count; ordinal++)
        {
            ii42_segment_page_header header;
            Buffer buffer;
            BlockNumber block_number;
            GenericXLogState *xlog_state = NULL;
            Page page;
            uint8 *page_content;
            Size remaining = object_size - consumed;
            Size used_bytes = Min(remaining, payload_capacity);

            if (reuse_range)
            {
                buffer = ReadBufferExtended(
                    index_relation,
                    MAIN_FORKNUM,
                    ref.start_block + ordinal,
                    RBM_NORMAL,
                    NULL
                );
                LockBuffer(buffer, BUFFER_LOCK_EXCLUSIVE);
                xlog_state = GenericXLogStart(index_relation);
                page = GenericXLogRegisterBuffer(
                    xlog_state,
                    buffer,
                    GENERIC_XLOG_FULL_IMAGE
                );
            }
            else
            {
                buffer = ExtendBufferedRel(
                    BMR_REL(index_relation),
                    MAIN_FORKNUM,
                    NULL,
                    EB_LOCK_FIRST | EB_SKIP_EXTENSION_LOCK
                );
                page = BufferGetPage(buffer);
            }
            block_number = BufferGetBlockNumber(buffer);
            if (block_number != ref.start_block + ordinal)
            {
                if (xlog_state != NULL)
                {
                    GenericXLogAbort(xlog_state);
                }
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (errmsg("ii42 segment page chain is not contiguous"))
                );
            }

            PageInit(page, BLCKSZ, 0);
            page_content = (uint8 *) PageGetContents(page);
            memset(&header, 0, sizeof(header));
            header.object_kind = object_kind;
            header.object_id = object_id;
            header.owner_manifest_id = owner_manifest_id;
            header.object_bytes = object_size;
            header.object_checksum = ref.object_checksum;
            header.ordinal = ordinal;
            header.page_count = page_count;
            header.used_bytes = (uint32) used_bytes;
            status = ii42_segment_page_header_serialize(
                &header,
                ii42_segment_page_content_bytes(),
                page_content,
                II42_SEGMENT_PAGE_HEADER_SIZE
            );
            if (status != II42_OK)
            {
                if (xlog_state != NULL)
                {
                    GenericXLogAbort(xlog_state);
                }
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (errmsg(
                        "failed to encode ii42 segment page: %s",
                        ii42_strerror(status)
                    ))
                );
            }
            memcpy(
                page_content + II42_SEGMENT_PAGE_HEADER_SIZE,
                object_bytes + consumed,
                used_bytes
            );
            ii42_segment_set_page_content_size(
                page,
                II42_SEGMENT_PAGE_HEADER_SIZE + used_bytes
            );
            if (xlog_state != NULL)
            {
                (void) GenericXLogFinish(xlog_state);
            }
            else
            {
                START_CRIT_SECTION();
                ii42_segment_mark_buffer_dirty_with_wal(
                    index_relation,
                    buffer
                );
                END_CRIT_SECTION();
            }
            UnlockReleaseBuffer(buffer);
            consumed += used_bytes;
        }
        if (consumed != object_size)
        {
            ereport(ERROR, (errmsg("ii42 segment page write was incomplete")));
        }
        *ref_out = ref;
    }
    PG_FINALLY();
    {
        if (extension_locked)
        {
            UnlockRelationForExtension(index_relation, ExclusiveLock);
        }
    }
    PG_END_TRY();
}

void
ii42_segment_pages_write(
    Relation index_relation,
    ii42_segment_object_kind object_kind,
    uint64 object_id,
    uint64 owner_manifest_id,
    const uint8 *object_bytes,
    Size object_size,
    ii42_segment_object_ref *ref_out
)
{
    ii42_segment_pages_write_internal(
        index_relation,
        object_kind,
        object_id,
        owner_manifest_id,
        object_bytes,
        object_size,
        NULL,
        ref_out
    );
}

void
ii42_segment_pages_write_l0_record_chain(
    Relation index_relation,
    uint64 segment_id,
    uint32 ordinal_base,
    uint64 sequence,
    const uint8 *record_bytes,
    Size record_size,
    ii42_l0_chain_write_result *result_out
)
{
    ii42_l0_chain_write_result result;
    Size fragment_capacity;
    Size consumed = 0;
    uint64 record_checksum;
    uint64 page_count;
    volatile bool extension_locked = false;
    bool reuse_range = false;

    if (index_relation == NULL || segment_id == 0 || sequence == 0 ||
        record_bytes == NULL || record_size < II42_L0_RECORD_HEADER_SIZE ||
        record_size > UINT32_MAX || result_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 L0 record chain write")));
    }
    fragment_capacity = ii42_l0_page_payload_capacity() -
        II42_L0_FRAME_HEADER_SIZE;
    if (fragment_capacity == 0)
    {
        ereport(ERROR, (errmsg("ii42 L0 page has no fragment capacity")));
    }
    page_count =
        1 + ((uint64) record_size - 1) / (uint64) fragment_capacity;
    if (page_count > II42_ACTIVE_L0_MAX_PAGES ||
        (uint64) ordinal_base + page_count >
            II42_ACTIVE_L0_MAX_PAGES)
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                errmsg("ii42 active L0 page bound exceeded")
            )
        );
    }

    memset(&result, 0, sizeof(result));
    result.page_count = (uint32) page_count;
    record_checksum = ii42_segment_blob_checksum(
        record_bytes,
        record_size
    );

    PG_TRY();
    {
        BlockNumber start_block;

        LockRelationForExtension(index_relation, ExclusiveLock);
        extension_locked = true;
        reuse_range = ii42_segment_claim_fsm_range(
            index_relation,
            (uint32) page_count,
            &start_block
        );
        if (!reuse_range)
        {
            start_block = RelationGetNumberOfBlocks(index_relation);
        }
        if (start_block == 0 ||
            (uint64) start_block + page_count > InvalidBlockNumber ||
            (reuse_range &&
             (uint64) start_block + page_count >
                 RelationGetNumberOfBlocks(index_relation)))
        {
            ereport(ERROR, (errmsg("ii42 L0 page range is invalid")));
        }
        result.head_block = start_block;
        result.tail_block =
            start_block + (BlockNumber) page_count - 1;

        for (uint32 page_index = 0;
             page_index < result.page_count;
             page_index++)
        {
            ii42_active_l0_page_header page_header;
            ii42_l0_frame_header frame_header;
            uint8 frame_bytes[II42_L0_FRAME_HEADER_SIZE];
            Buffer buffer;
            BlockNumber block_number;
            GenericXLogState *xlog_state = NULL;
            Page page;
            uint8 *page_content;
            Size fragment_size = Min(
                record_size - consumed,
                fragment_capacity
            );
            Size used_bytes =
                II42_L0_FRAME_HEADER_SIZE + fragment_size;
            ii42_status status;

            if (reuse_range)
            {
                buffer = ReadBufferExtended(
                    index_relation,
                    MAIN_FORKNUM,
                    start_block + page_index,
                    RBM_NORMAL,
                    NULL
                );
                LockBuffer(buffer, BUFFER_LOCK_EXCLUSIVE);
                xlog_state = GenericXLogStart(index_relation);
                page = GenericXLogRegisterBuffer(
                    xlog_state,
                    buffer,
                    GENERIC_XLOG_FULL_IMAGE
                );
            }
            else
            {
                buffer = ExtendBufferedRel(
                    BMR_REL(index_relation),
                    MAIN_FORKNUM,
                    NULL,
                    EB_LOCK_FIRST | EB_SKIP_EXTENSION_LOCK
                );
                page = BufferGetPage(buffer);
            }
            block_number = BufferGetBlockNumber(buffer);
            if (block_number != start_block + page_index)
            {
                if (xlog_state != NULL)
                {
                    GenericXLogAbort(xlog_state);
                }
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (errmsg("ii42 L0 page chain is not contiguous"))
                );
            }

            memset(&frame_header, 0, sizeof(frame_header));
            frame_header.flags = 0;
            if (consumed == 0)
            {
                frame_header.flags |= II42_L0_FRAME_FLAG_START;
            }
            if (consumed + fragment_size == record_size)
            {
                frame_header.flags |= II42_L0_FRAME_FLAG_END;
            }
            frame_header.sequence = sequence;
            frame_header.record_checksum = record_checksum;
            frame_header.record_bytes = (uint32) record_size;
            frame_header.fragment_offset = (uint32) consumed;
            frame_header.fragment_bytes = (uint32) fragment_size;
            status = ii42_l0_frame_header_serialize(
                &frame_header,
                frame_bytes,
                sizeof(frame_bytes)
            );
            if (status != II42_OK)
            {
                if (xlog_state != NULL)
                {
                    GenericXLogAbort(xlog_state);
                }
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (
                        errmsg("failed to encode ii42 L0 frame"),
                        errdetail(
                            "Validation failed: %s.",
                            ii42_strerror(status)
                        )
                    )
                );
            }

            PageInit(page, BLCKSZ, 0);
            page_content = (uint8 *) PageGetContents(page);
            memcpy(
                page_content + II42_ACTIVE_L0_PAGE_HEADER_SIZE,
                frame_bytes,
                sizeof(frame_bytes)
            );
            memcpy(
                page_content + II42_ACTIVE_L0_PAGE_HEADER_SIZE +
                    II42_L0_FRAME_HEADER_SIZE,
                record_bytes + consumed,
                fragment_size
            );

            memset(&page_header, 0, sizeof(page_header));
            page_header.segment_id = segment_id;
            page_header.min_sequence = sequence;
            page_header.max_sequence = sequence;
            page_header.payload_checksum = ii42_segment_blob_checksum(
                page_content + II42_ACTIVE_L0_PAGE_HEADER_SIZE,
                used_bytes
            );
            page_header.ordinal = ordinal_base + page_index;
            page_header.next_block =
                page_index + 1 < result.page_count
                    ? block_number + 1
                    : II42_ACTIVE_L0_NO_NEXT_BLOCK;
            page_header.frame_count = 1;
            page_header.used_bytes = (uint32) used_bytes;
            status = ii42_active_l0_page_header_serialize(
                &page_header,
                ii42_segment_page_content_bytes(),
                page_content,
                II42_ACTIVE_L0_PAGE_HEADER_SIZE
            );
            if (status != II42_OK)
            {
                if (xlog_state != NULL)
                {
                    GenericXLogAbort(xlog_state);
                }
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (
                        errmsg("failed to encode ii42 L0 page"),
                        errdetail(
                            "Validation failed: %s.",
                            ii42_strerror(status)
                        )
                    )
                );
            }
            ii42_segment_set_page_content_size(
                page,
                II42_ACTIVE_L0_PAGE_HEADER_SIZE + used_bytes
            );
            if (xlog_state != NULL)
            {
                (void) GenericXLogFinish(xlog_state);
            }
            else
            {
                START_CRIT_SECTION();
                ii42_segment_mark_buffer_dirty_with_wal(
                    index_relation,
                    buffer
                );
                END_CRIT_SECTION();
            }
            UnlockReleaseBuffer(buffer);
            consumed += fragment_size;
        }
        if (consumed != record_size)
        {
            ereport(ERROR, (errmsg("ii42 L0 record chain is incomplete")));
        }
        *result_out = result;
    }
    PG_FINALLY();
    {
        if (extension_locked)
        {
            UnlockRelationForExtension(index_relation, ExclusiveLock);
        }
    }
    PG_END_TRY();
}

uint8 *
ii42_segment_pages_read(
    Relation index_relation,
    const ii42_segment_object_ref *ref,
    Size *object_size_out
)
{
    uint8 *object_bytes;
    Size copied = 0;
    Size payload_capacity = ii42_segment_page_payload_capacity();

    if (index_relation == NULL || object_size_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 segment page read")));
    }
    *object_size_out = 0;
    ii42_segment_page_ref_validate(
        ref,
        RelationGetNumberOfBlocks(index_relation)
    );
    object_bytes = palloc((Size) ref->object_bytes);

    PG_TRY();
    {
        for (uint32 ordinal = 0; ordinal < ref->page_count; ordinal++)
        {
            ii42_segment_page_header header;
            Buffer buffer;
            Page page;
            PageHeader page_header;
            const uint8 *page_content;
            Size minimum_content;
            ii42_status status;

            buffer = ReadBufferExtended(
                index_relation,
                MAIN_FORKNUM,
                ref->start_block + ordinal,
                RBM_NORMAL,
                NULL
            );
            LockBuffer(buffer, BUFFER_LOCK_SHARE);
            page = BufferGetPage(buffer);
            page_header = (PageHeader) page;
            page_content = (const uint8 *) PageGetContents(page);
            status = ii42_segment_page_header_deserialize(
                page_content,
                II42_SEGMENT_PAGE_HEADER_SIZE,
                ii42_segment_page_content_bytes(),
                &header
            );
            if (status != II42_OK)
            {
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (errmsg(
                        "invalid ii42 segment page header: %s",
                        ii42_strerror(status)
                    ))
                );
            }
            minimum_content =
                MAXALIGN(SizeOfPageHeaderData) +
                II42_SEGMENT_PAGE_HEADER_SIZE +
                header.used_bytes;
            if (page_header->pd_lower < minimum_content ||
                header.object_kind != ref->object_kind ||
                header.object_id != ref->object_id ||
                header.owner_manifest_id != ref->owner_manifest_id ||
                header.object_bytes != ref->object_bytes ||
                header.object_checksum != ref->object_checksum ||
                header.ordinal != ordinal ||
                header.page_count != ref->page_count ||
                header.used_bytes > payload_capacity ||
                copied > ref->object_bytes - header.used_bytes)
            {
                UnlockReleaseBuffer(buffer);
                ereport(ERROR, (errmsg("ii42 segment page chain mismatch")));
            }
            memcpy(
                object_bytes + copied,
                page_content + II42_SEGMENT_PAGE_HEADER_SIZE,
                header.used_bytes
            );
            copied += header.used_bytes;
            UnlockReleaseBuffer(buffer);
        }
        if (copied != ref->object_bytes ||
            ii42_segment_blob_checksum(object_bytes, copied) !=
                ref->object_checksum)
        {
            ereport(ERROR, (errmsg("ii42 segment object checksum mismatch")));
        }
        *object_size_out = copied;
    }
    PG_CATCH();
    {
        pfree(object_bytes);
        PG_RE_THROW();
    }
    PG_END_TRY();
    return object_bytes;
}

void
ii42_segment_storage_snapshot_init(
    ii42_segment_storage_snapshot *snapshot
)
{
    if (snapshot == NULL)
    {
        return;
    }
    memset(snapshot, 0, sizeof(*snapshot));
    ii42_segment_manifest_init(&snapshot->manifest);
    ii42_segment_query_contract_init(&snapshot->query_contract);
    ii42_term_directory_init(&snapshot->term_directory);
    ii42_index_init(&snapshot->index_metadata);
    ii42_segment_read_view_init(&snapshot->read_view);
    ii42_l0_storage_snapshot_init(&snapshot->l0_snapshot);
}

static void
ii42_segment_storage_snapshot_free_term_folds(
    ii42_segment_storage_snapshot *snapshot
)
{
    free(snapshot->term_fold_states);
    free(snapshot->term_fold_plans);
    if (snapshot->term_fold_bundles != NULL)
    {
        for (uint32 bundle_index = 0;
             bundle_index < snapshot->term_fold_bundle_count;
             bundle_index++)
        {
            ii42_term_fold_bundle_free(
                &snapshot->term_fold_bundles[bundle_index]
            );
        }
        free(snapshot->term_fold_bundles);
    }
    snapshot->term_fold_states = NULL;
    snapshot->term_fold_plans = NULL;
    snapshot->term_fold_bundles = NULL;
    snapshot->term_fold_bundle_count = 0;
}

void
ii42_segment_storage_snapshot_free(
    ii42_segment_storage_snapshot *snapshot
)
{
    uint32 segment_index;

    if (snapshot == NULL)
    {
        return;
    }
    free(snapshot->l0_indices);
    free(snapshot->l0_values);
    if (snapshot->l0_block_allocations != NULL)
    {
        for (size_t allocation_index = 0;
             allocation_index < snapshot->l0_block_allocation_count;
             allocation_index++)
        {
            ii42_posting_block_records_free(
                snapshot->l0_block_allocations[allocation_index]
            );
        }
        free(snapshot->l0_block_allocations);
    }
    free(snapshot->retired_document_ids);
    free(snapshot->materialized_doc_frequencies);
    free(snapshot->lexical_catalog_refs);
    ii42_document_cow_block_extrema_free(
        snapshot->document_block_extrema
    );
    ii42_segment_storage_snapshot_free_term_folds(snapshot);
    ii42_l0_storage_snapshot_free(&snapshot->l0_snapshot);
    ii42_segment_read_view_free(&snapshot->read_view);
    ii42_index_free(&snapshot->index_metadata);
    if (snapshot->doc_tids != NULL)
    {
        pfree(snapshot->doc_tids);
    }
    if (snapshot->payloads != NULL)
    {
        for (segment_index = 0;
             segment_index < snapshot->manifest.segment_count;
             segment_index++)
        {
            ii42_segment_payload_free(
                &snapshot->payloads[segment_index]
            );
        }
    }
    if (snapshot->payload_views != NULL)
    {
        pfree(snapshot->payload_views);
    }
    if (snapshot->payloads != NULL)
    {
        pfree(snapshot->payloads);
    }
    ii42_term_directory_free(&snapshot->term_directory);
    ii42_segment_query_contract_free(&snapshot->query_contract);
    ii42_segment_manifest_free(&snapshot->manifest);
    memset(snapshot, 0, sizeof(*snapshot));
}

static void
ii42_segment_pages_report_codec_error(
    const char *object_name,
    ii42_status status
);

static bool ii42_segment_object_ref_is_zero(
    const ii42_segment_object_ref *ref
);

static bool ii42_segment_object_refs_equal(
    const ii42_segment_object_ref *left,
    const ii42_segment_object_ref *right
);

static void ii42_segment_pages_attach_query_vocabulary(
    Relation index_relation,
    const ii42_segment_manifest *manifest,
    const ii42_segment_object_ref *catalog_refs,
    ii42_segment_query_contract *contract
);

static void ii42_segment_pages_load_term_folds(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_storage_snapshot *snapshot
);

typedef struct ii42_segment_document_metadata_build
{
    ii42_segment_storage_snapshot *snapshot;
    uint8 *available_document_slots;
    uint64 next_document_slot;
    uint64 visible_document_count;
    uint64 total_document_length;
    size_t retired_capacity;
    ii42_status status;
} ii42_segment_document_metadata_build;

static void
ii42_segment_pages_collect_document_metadata(
    void *context,
    const ii42_document_cow_record *record
)
{
    ii42_segment_document_metadata_build *build = context;
    ii42_segment_storage_snapshot *snapshot;
    const ii42_document_version_record *version;
    uint32 document_id;
    bool aborted;
    bool retired;

    if (build == NULL || record == NULL || build->status != II42_OK)
    {
        return;
    }
    snapshot = build->snapshot;
    version = &record->version;
    if (snapshot == NULL ||
        version->document_slot != build->next_document_slot ||
        version->document_slot >= snapshot->index_metadata.num_docs)
    {
        build->status = II42_ERR_FORMAT;
        return;
    }
    document_id = (uint32) version->document_slot;
    build->next_document_slot++;
    aborted = (version->flags &
               II42_DOCUMENT_VERSION_FLAG_ABORTED_HOLE) != 0;
    retired = record->retirement.retirement_sequence != 0;
    snapshot->index_metadata.doc_lengths[document_id] =
        version->document_length;
    if (aborted)
    {
        build->available_document_slots[document_id] = 2;
        return;
    }
    build->available_document_slots[document_id] = 1;
    if (retired)
    {
        uint32 *resized;
        size_t next_capacity;

        if (snapshot->retired_document_count ==
            build->retired_capacity)
        {
            next_capacity = build->retired_capacity == 0
                ? 16
                : build->retired_capacity * 2;
            if (next_capacity < build->retired_capacity ||
                next_capacity > snapshot->index_metadata.num_docs)
            {
                next_capacity = snapshot->index_metadata.num_docs;
            }
            if (next_capacity <= build->retired_capacity ||
                next_capacity > SIZE_MAX / sizeof(*resized))
            {
                build->status = II42_ERR_RANGE;
                return;
            }
            resized = realloc(
                snapshot->retired_document_ids,
                next_capacity * sizeof(*resized)
            );
            if (resized == NULL)
            {
                build->status = II42_ERR_NOMEM;
                return;
            }
            snapshot->retired_document_ids = resized;
            build->retired_capacity = next_capacity;
        }
        snapshot->retired_document_ids[
            snapshot->retired_document_count++
        ] = document_id;
        return;
    }
    if (UINT64_MAX - build->total_document_length <
        version->document_length)
    {
        build->status = II42_ERR_RANGE;
        return;
    }
    ItemPointerSet(
        &snapshot->doc_tids[document_id],
        version->heap_block,
        version->heap_offset
    );
    build->visible_document_count++;
    build->total_document_length += version->document_length;
}

static void
ii42_segment_pages_build_document_metadata(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_storage_snapshot *snapshot
)
{
    ii42_segment_document_metadata_build build;

    memset(&build, 0, sizeof(build));
    build.snapshot = snapshot;
    build.status = II42_OK;
    if (snapshot->index_metadata.num_docs > 0)
    {
        snapshot->doc_tids = palloc0(
            (Size) snapshot->index_metadata.num_docs *
            sizeof(*snapshot->doc_tids)
        );
        build.available_document_slots = palloc0(
            (Size) snapshot->index_metadata.num_docs *
            sizeof(*build.available_document_slots)
        );
        ii42_segment_pages_visit_document_records(
            index_relation,
            root,
            &snapshot->manifest,
            ii42_segment_pages_collect_document_metadata,
            &build
        );
    }
    if (build.status == II42_OK &&
        (build.next_document_slot !=
             snapshot->index_metadata.num_docs ||
         build.visible_document_count !=
             snapshot->manifest.visible_document_count ||
         build.total_document_length !=
             snapshot->manifest.total_document_length))
    {
        build.status = II42_ERR_FORMAT;
    }
    if (build.status == II42_OK)
    {
        build.status =
            ii42_segment_payload_document_references_validate(
                &snapshot->manifest,
                snapshot->payloads,
                snapshot->manifest.segment_count,
                build.available_document_slots,
                snapshot->index_metadata.num_docs
            );
    }
    if (build.available_document_slots != NULL)
    {
        pfree(build.available_document_slots);
    }
    if (build.status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW document metadata",
            build.status
        );
    }
    if (snapshot->retired_document_count == 0)
    {
        free(snapshot->retired_document_ids);
        snapshot->retired_document_ids = NULL;
    }
    else if (snapshot->retired_document_count <
             build.retired_capacity)
    {
        uint32 *resized = realloc(
            snapshot->retired_document_ids,
            (size_t) snapshot->retired_document_count *
                sizeof(*resized)
        );

        if (resized != NULL)
        {
            snapshot->retired_document_ids = resized;
        }
    }
}

static void
ii42_segment_pages_report_codec_error(
    const char *object_name,
    ii42_status status
)
{
    ereport(
        ERROR,
        (errmsg(
            "invalid ii42 %s object: %s",
            object_name,
            ii42_strerror(status)
        ))
    );
}

static void
ii42_segment_pages_add_retired_ranges(
    ii42_block_range_inventory *inventory,
    const ii42_block_range *ranges,
    size_t range_count,
    ii42_status *status_out
)
{
    if (*status_out != II42_OK)
    {
        return;
    }
    if ((range_count == 0) != (ranges == NULL))
    {
        *status_out = II42_ERR_FORMAT;
        return;
    }
    for (size_t index = 0; index < range_count; index++)
    {
        *status_out = ii42_block_range_inventory_add(
            inventory,
            ranges[index].start_block,
            ranges[index].block_count
        );
        if (*status_out != II42_OK)
        {
            return;
        }
    }
}

static void
ii42_segment_pages_prepare_retired_ranges(
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    uint32 first_retired_segment,
    uint32 retired_segment_count,
    const ii42_term_cow_tree *term_patch,
    const ii42_document_cow_tree *document_patch,
    const ii42_lexicon_cow_tree *lexicon_patch,
    const ii42_l0_storage_snapshot *retired_l0,
    const ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_cow_result *result,
    ii42_segment_manifest *next_manifest
)
{
    ii42_block_range_inventory inventory;
    const ii42_block_range *carried_ranges;
    size_t carried_range_count;
    ii42_status status;

    if (build_root == NULL || old_manifest == NULL || result == NULL ||
        next_manifest == NULL ||
        first_retired_segment > old_manifest->segment_count ||
        retired_segment_count >
            old_manifest->segment_count - first_retired_segment)
    {
        ereport(ERROR, (errmsg("invalid ii42 retirement transition")));
    }
    free(next_manifest->retired_ranges);
    next_manifest->retired_ranges = NULL;
    next_manifest->retired_range_count = 0;
    if (reuse_arena != NULL && reuse_arena->reader_fenced &&
        reuse_arena->allocator.initialized)
    {
        uint64 handoff_blocks = 0;

        if (reuse_arena->allocator.range_count >
            II42_SEGMENT_MANIFEST_MAX_RETIRED_RANGES)
        {
            ereport(ERROR, (errmsg("ii42 FSM handoff range overflow")));
        }
        for (size_t index = 0;
             index < reuse_arena->allocator.range_count;
             index++)
        {
            const ii42_block_range *range =
                &reuse_arena->allocator.ranges[index];

            if (UINT32_MAX - handoff_blocks < range->block_count)
            {
                ereport(ERROR, (errmsg("ii42 FSM handoff is too large")));
            }
            result->fsm_handoff_ranges[index] = *range;
            handoff_blocks += range->block_count;
        }
        result->fsm_handoff_range_count =
            (uint32) reuse_arena->allocator.range_count;
        result->fsm_handoff_block_count = (uint32) handoff_blocks;
        carried_ranges = NULL;
        carried_range_count = 0;
    }
    else
    {
        carried_ranges = old_manifest->retired_ranges;
        carried_range_count = old_manifest->retired_range_count;
    }

    ii42_block_range_inventory_init(&inventory);
    for (size_t index = 0; index < carried_range_count; index++)
    {
        status = ii42_block_range_inventory_add(
            &inventory,
            carried_ranges[index].start_block,
            carried_ranges[index].block_count
        );
        if (status != II42_OK)
        {
            goto fail;
        }
    }
    status = ii42_block_range_inventory_add(
        &inventory,
        build_root->manifest.start_block,
        build_root->manifest.page_count
    );
    if (status != II42_OK)
    {
        goto fail;
    }
    for (uint32 offset = 0; offset < retired_segment_count; offset++)
    {
        const ii42_segment_descriptor *segment =
            &old_manifest->segments[first_retired_segment + offset];

        status = ii42_block_range_inventory_add(
            &inventory,
            segment->start_block,
            segment->block_count
        );
        if (status != II42_OK)
        {
            goto fail;
        }
    }
    if (term_patch != NULL)
    {
        ii42_segment_pages_add_retired_ranges(
            &inventory,
            term_patch->retired_ranges,
            term_patch->retired_range_count,
            &status
        );
    }
    if (document_patch != NULL)
    {
        ii42_segment_pages_add_retired_ranges(
            &inventory,
            document_patch->retired_ranges,
            document_patch->retired_range_count,
            &status
        );
    }
    if (lexicon_patch != NULL)
    {
        ii42_segment_pages_add_retired_ranges(
            &inventory,
            lexicon_patch->retired_ranges,
            lexicon_patch->retired_range_count,
            &status
        );
    }
    if (retired_l0 != NULL)
    {
        if ((retired_l0->page_count == 0) !=
                (retired_l0->page_blocks == NULL))
        {
            status = II42_ERR_FORMAT;
        }
        for (uint32 index = 0;
             status == II42_OK && index < retired_l0->page_count;
             index++)
        {
            status = ii42_block_range_inventory_add(
                &inventory,
                retired_l0->page_blocks[index],
                1
            );
        }
    }
    if (status != II42_OK)
    {
        goto fail;
    }
    status = ii42_block_range_inventory_finalize(
        &inventory,
        build_root->published_block_high_watermark
    );
    if (status != II42_OK)
    {
        goto fail;
    }
    while (inventory.range_count >
           II42_SEGMENT_MANIFEST_MAX_RETIRED_RANGES)
    {
        size_t smallest = 0;

        for (size_t index = 1;
             index < inventory.range_count;
             index++)
        {
            if (inventory.ranges[index].block_count <
                    inventory.ranges[smallest].block_count ||
                (inventory.ranges[index].block_count ==
                     inventory.ranges[smallest].block_count &&
                 inventory.ranges[index].start_block >
                     inventory.ranges[smallest].start_block))
            {
                smallest = index;
            }
        }
        if (smallest + 1 < inventory.range_count)
        {
            memmove(
                &inventory.ranges[smallest],
                &inventory.ranges[smallest + 1],
                (inventory.range_count - smallest - 1) *
                    sizeof(*inventory.ranges)
            );
        }
        inventory.range_count--;
    }
    next_manifest->retired_ranges = calloc(
        inventory.range_count,
        sizeof(*next_manifest->retired_ranges)
    );
    if (next_manifest->retired_ranges == NULL)
    {
        status = II42_ERR_NOMEM;
        goto fail;
    }
    memcpy(
        next_manifest->retired_ranges,
        inventory.ranges,
        inventory.range_count *
            sizeof(*next_manifest->retired_ranges)
    );
    next_manifest->retired_range_count =
        (uint32) inventory.range_count;
    ii42_block_range_inventory_free(&inventory);
    return;

fail:
    ii42_block_range_inventory_free(&inventory);
    ii42_segment_pages_report_codec_error(
        "retirement transition",
        status
    );
}

typedef struct ii42_term_cow_page_loader_context
{
    Relation index_relation;
    ii42_term_cow_object root_object;
    uint32 published_block_high_watermark;
    uint64 max_owner_manifest_id;
    bool root_available;
} ii42_term_cow_page_loader_context;

typedef struct ii42_document_cow_page_loader_context
{
    Relation index_relation;
    ii42_document_cow_object root_object;
    uint32 published_block_high_watermark;
    uint64 max_owner_manifest_id;
    bool root_available;
} ii42_document_cow_page_loader_context;

typedef struct ii42_lexicon_cow_page_loader_context
{
    Relation index_relation;
    ii42_lexicon_cow_object root_object;
    uint32 published_block_high_watermark;
    uint64 max_owner_manifest_id;
    bool root_available;
} ii42_lexicon_cow_page_loader_context;

static bool
ii42_segment_pages_lexicon_cow_refs_equal(
    const ii42_lexicon_cow_ref *left,
    const ii42_lexicon_cow_ref *right
)
{
    return left != NULL && right != NULL &&
        left->kind == right->kind &&
        left->start_block == right->start_block &&
        left->page_count == right->page_count &&
        left->reserved == right->reserved &&
        left->object_id == right->object_id &&
        left->owner_manifest_id == right->owner_manifest_id &&
        left->object_bytes == right->object_bytes &&
        left->checksum == right->checksum &&
        left->blob_checksum == right->blob_checksum;
}

static ii42_status
ii42_segment_pages_load_lexicon_cow_object(
    void *context,
    const ii42_lexicon_cow_ref *ref,
    ii42_lexicon_cow_object *object_out
)
{
    ii42_lexicon_cow_page_loader_context *loader = context;
    ii42_segment_object_ref storage_ref;
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (loader == NULL || loader->index_relation == NULL ||
        ref == NULL || object_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    if (loader->root_available &&
        ii42_segment_pages_lexicon_cow_refs_equal(
            &loader->root_object.ref,
            ref
        ))
    {
        *object_out = loader->root_object;
        loader->root_available = false;
        return II42_OK;
    }

    status = ii42_lexicon_cow_ref_as_segment_object_ref(
        ref,
        &storage_ref
    );
    if (status != II42_OK ||
        storage_ref.owner_manifest_id >
            loader->max_owner_manifest_id ||
        ii42_segment_object_ref_validate(
            &storage_ref,
            loader->published_block_high_watermark) != II42_OK)
    {
        return status == II42_OK ? II42_ERR_FORMAT : status;
    }
    bytes = ii42_segment_pages_read(
        loader->index_relation,
        &storage_ref,
        &size
    );
    status = ii42_lexicon_cow_object_deserialize(
        bytes,
        size,
        object_out
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        return status;
    }
    return ii42_lexicon_cow_object_bind_storage(
        object_out,
        &storage_ref
    );
}

static ii42_status
ii42_segment_pages_open_lexicon_cow(
    Relation index_relation,
    const ii42_segment_object_ref *root_ref,
    uint32 published_block_high_watermark,
    uint64 max_owner_manifest_id,
    ii42_lexicon_cow_page_loader_context *loader
)
{
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (index_relation == NULL || root_ref == NULL || loader == NULL ||
        root_ref->object_kind != II42_SEGMENT_OBJECT_LEXICON_LOOKUP ||
        root_ref->owner_manifest_id > max_owner_manifest_id ||
        ii42_segment_object_ref_validate(
            root_ref,
            published_block_high_watermark) != II42_OK)
    {
        return II42_ERR_INVALID;
    }
    memset(loader, 0, sizeof(*loader));
    loader->index_relation = index_relation;
    loader->published_block_high_watermark =
        published_block_high_watermark;
    loader->max_owner_manifest_id = max_owner_manifest_id;
    bytes = ii42_segment_pages_read(index_relation, root_ref, &size);
    status = ii42_lexicon_cow_object_deserialize(
        bytes,
        size,
        &loader->root_object
    );
    pfree(bytes);
    if (status == II42_OK)
    {
        status = ii42_lexicon_cow_object_bind_storage(
            &loader->root_object,
            root_ref
        );
    }
    if (status == II42_OK)
    {
        loader->root_available = true;
    }
    return status;
}

static bool
ii42_segment_pages_document_cow_refs_equal(
    const ii42_document_cow_ref *left,
    const ii42_document_cow_ref *right
)
{
    return left != NULL && right != NULL &&
        left->kind == right->kind &&
        left->start_block == right->start_block &&
        left->page_count == right->page_count &&
        left->reserved == right->reserved &&
        left->object_id == right->object_id &&
        left->owner_manifest_id == right->owner_manifest_id &&
        left->object_bytes == right->object_bytes &&
        left->checksum == right->checksum &&
        left->first_document_slot == right->first_document_slot &&
        left->document_slot_count == right->document_slot_count &&
        left->live_document_count == right->live_document_count &&
        left->semantic_pending_count ==
            right->semantic_pending_count &&
        left->earliest_retry_after == right->earliest_retry_after;
}

static ii42_status
ii42_segment_pages_load_document_cow_object(
    void *context,
    const ii42_document_cow_ref *ref,
    ii42_document_cow_object *object_out
)
{
    ii42_document_cow_page_loader_context *loader = context;
    ii42_segment_object_ref storage_ref;
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (loader == NULL || loader->index_relation == NULL ||
        ref == NULL || object_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    if (loader->root_available &&
        ii42_segment_pages_document_cow_refs_equal(
            &loader->root_object.ref,
            ref
        ))
    {
        *object_out = loader->root_object;
        loader->root_available = false;
        return II42_OK;
    }

    status = ii42_document_cow_ref_as_segment_object_ref(
        ref,
        &storage_ref
    );
    if (status != II42_OK ||
        storage_ref.owner_manifest_id >
            loader->max_owner_manifest_id ||
        ii42_segment_object_ref_validate(
            &storage_ref,
            loader->published_block_high_watermark) != II42_OK)
    {
        return status == II42_OK ? II42_ERR_FORMAT : status;
    }
    bytes = ii42_segment_pages_read(
        loader->index_relation,
        &storage_ref,
        &size
    );
    status = ii42_document_cow_object_deserialize(
        bytes,
        size,
        object_out
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        return status;
    }
    return ii42_document_cow_object_bind_storage(
        object_out,
        &storage_ref
    );
}

static ii42_status
ii42_segment_pages_open_document_cow(
    Relation index_relation,
    const ii42_segment_object_ref *root_ref,
    uint32 published_block_high_watermark,
    uint64 max_owner_manifest_id,
    ii42_document_cow_page_loader_context *loader
)
{
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (index_relation == NULL || root_ref == NULL || loader == NULL ||
        root_ref->object_kind !=
            II42_SEGMENT_OBJECT_DOCUMENT_DIRECTORY ||
        root_ref->owner_manifest_id > max_owner_manifest_id ||
        ii42_segment_object_ref_validate(
            root_ref,
            published_block_high_watermark) != II42_OK)
    {
        return II42_ERR_INVALID;
    }
    memset(loader, 0, sizeof(*loader));
    loader->index_relation = index_relation;
    loader->published_block_high_watermark =
        published_block_high_watermark;
    loader->max_owner_manifest_id = max_owner_manifest_id;
    bytes = ii42_segment_pages_read(
        index_relation,
        root_ref,
        &size
    );
    status = ii42_document_cow_object_deserialize(
        bytes,
        size,
        &loader->root_object
    );
    pfree(bytes);
    if (status == II42_OK)
    {
        status = ii42_document_cow_object_bind_storage(
            &loader->root_object,
            root_ref
        );
    }
    if (status == II42_OK)
    {
        loader->root_available = true;
    }
    return status;
}

static bool
ii42_segment_pages_term_cow_refs_equal(
    const ii42_term_cow_ref *left,
    const ii42_term_cow_ref *right
)
{
    return left != NULL && right != NULL &&
        left->kind == right->kind &&
        left->start_block == right->start_block &&
        left->page_count == right->page_count &&
        left->reserved == right->reserved &&
        left->object_id == right->object_id &&
        left->owner_manifest_id == right->owner_manifest_id &&
        left->object_bytes == right->object_bytes &&
        left->checksum == right->checksum &&
        left->blob_checksum == right->blob_checksum;
}

static ii42_status
ii42_segment_pages_load_term_cow_object(
    void *context,
    const ii42_term_cow_ref *ref,
    ii42_term_cow_object *object_out
)
{
    ii42_term_cow_page_loader_context *loader = context;
    ii42_segment_object_ref storage_ref;
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (loader == NULL || loader->index_relation == NULL ||
        ref == NULL || object_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    if (loader->root_available &&
        ii42_segment_pages_term_cow_refs_equal(
            &loader->root_object.ref,
            ref
        ))
    {
        *object_out = loader->root_object;
        loader->root_available = false;
        return II42_OK;
    }

    status = ii42_term_cow_ref_as_segment_object_ref(
        ref,
        &storage_ref
    );
    if (status != II42_OK ||
        storage_ref.owner_manifest_id >
            loader->max_owner_manifest_id ||
        ii42_segment_object_ref_validate(
            &storage_ref,
            loader->published_block_high_watermark) != II42_OK)
    {
        return status == II42_OK ? II42_ERR_FORMAT : status;
    }
    bytes = ii42_segment_pages_read(
        loader->index_relation,
        &storage_ref,
        &size
    );
    status = ii42_term_cow_object_deserialize(
        bytes,
        size,
        object_out
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        return status;
    }
    return ii42_term_cow_object_bind_storage(
        object_out,
        &storage_ref
    );
}

static ii42_status
ii42_segment_pages_open_term_cow(
    Relation index_relation,
    const ii42_segment_object_ref *root_ref,
    uint32 published_block_high_watermark,
    uint64 max_owner_manifest_id,
    ii42_term_cow_page_loader_context *loader
)
{
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (index_relation == NULL || root_ref == NULL || loader == NULL ||
        root_ref->owner_manifest_id > max_owner_manifest_id ||
        ii42_segment_object_ref_validate(
            root_ref,
            published_block_high_watermark) != II42_OK)
    {
        return II42_ERR_INVALID;
    }
    memset(loader, 0, sizeof(*loader));
    loader->index_relation = index_relation;
    loader->published_block_high_watermark =
        published_block_high_watermark;
    loader->max_owner_manifest_id = max_owner_manifest_id;
    bytes = ii42_segment_pages_read(
        index_relation,
        root_ref,
        &size
    );
    status = ii42_term_cow_object_deserialize(
        bytes,
        size,
        &loader->root_object
    );
    pfree(bytes);
    if (status == II42_OK)
    {
        status = ii42_term_cow_object_bind_storage(
            &loader->root_object,
            root_ref
        );
    }
    if (status == II42_OK)
    {
        loader->root_available = true;
    }
    return status;
}

static void
ii42_segment_pages_write_term_cow_objects_internal(
    Relation index_relation,
    ii42_term_cow_tree *tree,
    uint64 first_object_id,
    uint64 owner_manifest_id,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_object_ref *root_out
)
{
    uint8_t *bytes = NULL;
    size_t size = 0;
    ii42_status status;

    if (index_relation == NULL || tree == NULL ||
        first_object_id == 0 ||
        first_object_id > tree->object_count ||
        owner_manifest_id == 0 || root_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW term-object write")));
    }
    memset(root_out, 0, sizeof(*root_out));

    PG_TRY();
    {
        for (uint64 object_id = first_object_id;
             object_id <= tree->object_count;
             object_id++)
        {
            ii42_segment_object_ref storage_ref;

            status = ii42_term_cow_tree_prepare_object_for_storage(
                tree,
                object_id,
                &bytes,
                &size
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "COW term object",
                    status
                );
            }
            ii42_segment_pages_write_internal(
                index_relation,
                II42_SEGMENT_OBJECT_TERM_DIRECTORY,
                object_id,
                owner_manifest_id,
                bytes,
                size,
                reuse_arena,
                &storage_ref
            );
            free(bytes);
            bytes = NULL;
            size = 0;
            status = ii42_term_cow_tree_bind_object_storage(
                tree,
                object_id,
                &storage_ref
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "COW term-object page binding",
                    status
                );
            }
        }
        status = ii42_term_cow_ref_as_segment_object_ref(
            &tree->root,
            root_out
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term root",
                status
            );
        }
    }
    PG_FINALLY();
    {
        free(bytes);
    }
    PG_END_TRY();
}

void
ii42_segment_pages_write_term_cow_objects(
    Relation index_relation,
    ii42_term_cow_tree *tree,
    uint64 first_object_id,
    uint64 owner_manifest_id,
    ii42_segment_object_ref *root_out
)
{
    ii42_segment_pages_write_term_cow_objects_internal(
        index_relation,
        tree,
        first_object_id,
        owner_manifest_id,
        NULL,
        root_out
    );
}

static void
ii42_segment_pages_write_lexicon_cow_objects_internal(
    Relation index_relation,
    ii42_lexicon_cow_tree *tree,
    uint64 owner_manifest_id,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_object_ref *root_out
)
{
    uint8_t *bytes = NULL;
    size_t size = 0;
    ii42_status status;

    if (index_relation == NULL || tree == NULL ||
        owner_manifest_id == 0 || root_out == NULL)
    {
        ereport(
            ERROR,
            (errmsg("invalid ii42 COW lexical-lookup write"))
        );
    }
    memset(root_out, 0, sizeof(*root_out));

    PG_TRY();
    {
        for (uint64 object_id = 1;
             object_id <= tree->object_count;
             object_id++)
        {
            ii42_segment_object_ref storage_ref;

            status =
                ii42_lexicon_cow_tree_prepare_object_for_storage(
                    tree,
                    object_id,
                    &bytes,
                    &size
                );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "COW lexical-lookup object",
                    status
                );
            }
            ii42_segment_pages_write_internal(
                index_relation,
                II42_SEGMENT_OBJECT_LEXICON_LOOKUP,
                object_id,
                owner_manifest_id,
                bytes,
                size,
                reuse_arena,
                &storage_ref
            );
            free(bytes);
            bytes = NULL;
            size = 0;
            status = ii42_lexicon_cow_tree_bind_object_storage(
                tree,
                object_id,
                &storage_ref
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "COW lexical-lookup page binding",
                    status
                );
            }
        }
        status = ii42_lexicon_cow_ref_as_segment_object_ref(
            &tree->root,
            root_out
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW lexical-lookup root",
                status
            );
        }
    }
    PG_FINALLY();
    {
        free(bytes);
    }
    PG_END_TRY();
}

void
ii42_segment_pages_write_lexicon_cow_objects(
    Relation index_relation,
    ii42_lexicon_cow_tree *tree,
    uint64 owner_manifest_id,
    ii42_segment_object_ref *root_out
)
{
    ii42_segment_pages_write_lexicon_cow_objects_internal(
        index_relation,
        tree,
        owner_manifest_id,
        NULL,
        root_out
    );
}

bool
ii42_segment_pages_lookup_lexicon(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const uint8 *bytes,
    Size bytes_len,
    uint32 *term_id_out
)
{
    ii42_lexicon_cow_page_loader_context loader;
    bool found = false;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        bytes == NULL || bytes_len == 0 || term_id_out == NULL ||
        (manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP) == 0)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW lexical lookup")));
    }
    status = ii42_segment_pages_open_lexicon_cow(
        index_relation,
        &manifest->lexicon_lookup,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_lexicon_cow_lookup_external(
            &loader.root_object.ref,
            manifest->lexicon_hash_seed,
            bytes,
            bytes_len,
            ii42_segment_pages_load_lexicon_cow_object,
            &loader,
            term_id_out,
            &found
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW lexical lookup",
            status
        );
    }
    return found;
}

void
ii42_segment_pages_load_term_cow_record(
    Relation index_relation,
    const ii42_segment_object_ref *root_ref,
    uint32 vocab_size,
    uint32 term_id,
    ii42_term_cow_record *record_out
)
{
    ii42_term_cow_page_loader_context loader;
    ii42_status status;

    if (index_relation == NULL || root_ref == NULL ||
        record_out == NULL || vocab_size == 0 ||
        term_id >= vocab_size)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW term lookup")));
    }
    status = ii42_segment_pages_open_term_cow(
        index_relation,
        root_ref,
        UINT32_MAX,
        root_ref->owner_manifest_id,
        &loader
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW term root",
            status
        );
    }
    status = ii42_term_cow_lookup_external(
        &loader.root_object.ref,
        vocab_size,
        term_id,
        ii42_segment_pages_load_term_cow_object,
        &loader,
        record_out
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW term lookup",
            status
        );
    }
}

static void
ii42_segment_pages_write_document_cow_objects_internal(
    Relation index_relation,
    ii42_document_cow_tree *tree,
    uint64 owner_manifest_id,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_object_ref *root_out
)
{
    uint8_t *bytes = NULL;
    size_t size = 0;
    ii42_status status;

    if (index_relation == NULL || tree == NULL ||
        tree->object_count == 0 ||
        owner_manifest_id == 0 || root_out == NULL)
    {
        ereport(
            ERROR,
            (errmsg("invalid ii42 COW document-object write"))
        );
    }
    memset(root_out, 0, sizeof(*root_out));

    PG_TRY();
    {
        for (uint64 object_id = 1;
             object_id <= tree->object_count;
             object_id++)
        {
            ii42_segment_object_ref storage_ref;

            status =
                ii42_document_cow_tree_prepare_object_for_storage(
                    tree,
                    object_id,
                    &bytes,
                    &size
                );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "COW document object",
                    status
                );
            }
            ii42_segment_pages_write_internal(
                index_relation,
                II42_SEGMENT_OBJECT_DOCUMENT_DIRECTORY,
                object_id,
                owner_manifest_id,
                bytes,
                size,
                reuse_arena,
                &storage_ref
            );
            free(bytes);
            bytes = NULL;
            size = 0;
            status = ii42_document_cow_tree_bind_object_storage(
                tree,
                object_id,
                &storage_ref
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "COW document-object page binding",
                    status
                );
            }
        }
        status = ii42_document_cow_ref_as_segment_object_ref(
            &tree->root,
            root_out
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW document root",
                status
            );
        }
    }
    PG_FINALLY();
    {
        free(bytes);
    }
    PG_END_TRY();
}

void
ii42_segment_pages_write_document_cow_objects(
    Relation index_relation,
    ii42_document_cow_tree *tree,
    uint64 owner_manifest_id,
    ii42_segment_object_ref *root_out
)
{
    ii42_segment_pages_write_document_cow_objects_internal(
        index_relation,
        tree,
        owner_manifest_id,
        NULL,
        root_out
    );
}

void
ii42_segment_pages_load_document_record(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    uint64 document_slot,
    ii42_document_cow_record *record_out
)
{
    ii42_document_cow_page_loader_context loader;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        record_out == NULL ||
        document_slot >= manifest->document_slot_count)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW document lookup")));
    }
    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_document_cow_lookup_external(
            &loader.root_object.ref,
            manifest->document_slot_count,
            document_slot,
            ii42_segment_pages_load_document_cow_object,
            &loader,
            record_out
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW document lookup",
            status
        );
    }
}

typedef struct ii42_segment_pages_document_record_visit
{
    ii42_segment_document_record_visitor visitor;
    void *visitor_context;
} ii42_segment_pages_document_record_visit;

static ii42_status
ii42_segment_pages_visit_document_object(
    void *context,
    const ii42_document_cow_object *object
)
{
    ii42_segment_pages_document_record_visit *visit = context;

    if (visit == NULL || visit->visitor == NULL || object == NULL)
    {
        return II42_ERR_INVALID;
    }
    if (object->ref.kind != II42_DOCUMENT_COW_OBJECT_LEAF)
    {
        return II42_OK;
    }
    for (uint32 record_index = 0;
         record_index < object->value.leaf.record_count;
         record_index++)
    {
        visit->visitor(
            visit->visitor_context,
            &object->value.leaf.records[record_index]
        );
    }
    return II42_OK;
}

void
ii42_segment_pages_visit_document_records(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    ii42_segment_document_record_visitor visitor,
    void *visitor_context
)
{
    ii42_segment_pages_document_record_visit visit;
    ii42_document_cow_page_loader_context loader;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        visitor == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW document traversal")));
    }
    if (manifest->document_slot_count == 0)
    {
        return;
    }
    visit.visitor = visitor;
    visit.visitor_context = visitor_context;
    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_document_cow_visit_external(
            &loader.root_object.ref,
            manifest->document_slot_count,
            ii42_segment_pages_load_document_cow_object,
            &loader,
            ii42_segment_pages_visit_document_object,
            &visit
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW document traversal",
            status
        );
    }
}

void
ii42_segment_pages_load_document_summary(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    uint64 *live_document_count_out,
    uint64 *semantic_pending_count_out,
    int64 *earliest_retry_after_out
)
{
    ii42_document_cow_page_loader_context loader;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        live_document_count_out == NULL ||
        semantic_pending_count_out == NULL ||
        earliest_retry_after_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW document summary")));
    }
    *live_document_count_out = 0;
    *semantic_pending_count_out = 0;
    *earliest_retry_after_out = INT64_MAX;
    if (manifest->document_slot_count == 0)
    {
        return;
    }

    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW document summary",
            status
        );
    }
    *live_document_count_out =
        loader.root_object.ref.live_document_count;
    *semantic_pending_count_out =
        loader.root_object.ref.semantic_pending_count;
    *earliest_retry_after_out =
        loader.root_object.ref.earliest_retry_after;
}

void
ii42_segment_pages_load_document_block_extrema(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_segment_query_contract *query_contract,
    uint32 block_id,
    ii42_document_cow_length_extrema *extrema_out
)
{
    ii42_document_cow_page_loader_context loader;
    uint64 block_size;
    uint64 first_document_slot;
    uint64 range_document_slot_count;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        query_contract == NULL || extrema_out == NULL ||
        ii42_segment_query_contract_validate(
            query_contract,
            manifest) != II42_OK)
    {
        ereport(
            ERROR,
            (errmsg("invalid ii42 COW document-block lookup"))
        );
    }
    memset(extrema_out, 0, sizeof(*extrema_out));
    block_size = UINT64_C(1) << query_contract->block_shift;
    first_document_slot =
        (uint64) block_id << query_contract->block_shift;
    if (first_document_slot >= manifest->document_slot_count)
    {
        ereport(
            ERROR,
            (errmsg("ii42 document block is outside the manifest"))
        );
    }
    range_document_slot_count =
        manifest->document_slot_count - first_document_slot;
    if (range_document_slot_count > block_size)
    {
        range_document_slot_count = block_size;
    }

    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_document_cow_length_extrema_external(
            &loader.root_object.ref,
            manifest->document_slot_count,
            first_document_slot,
            range_document_slot_count,
            ii42_segment_pages_load_document_cow_object,
            &loader,
            extrema_out
        );
    }
    if (status != II42_OK || extrema_out->document_count == 0)
    {
        ii42_segment_pages_report_codec_error(
            "COW document-block lookup",
            status == II42_OK ? II42_ERR_FORMAT : status
        );
    }
}

static void
ii42_segment_pages_load_document_block_extrema_all(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_segment_query_contract *query_contract,
    ii42_document_cow_length_extrema **extrema_out,
    size_t *extrema_count_out
)
{
    ii42_document_cow_page_loader_context loader;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        query_contract == NULL || extrema_out == NULL ||
        extrema_count_out == NULL ||
        ii42_segment_query_contract_validate(
            query_contract,
            manifest) != II42_OK)
    {
        ereport(
            ERROR,
            (errmsg("invalid ii42 COW document-block materialization"))
        );
    }
    *extrema_out = NULL;
    *extrema_count_out = 0;
    if (manifest->document_slot_count == 0)
    {
        return;
    }

    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_document_cow_block_extrema_external(
            &loader.root_object.ref,
            manifest->document_slot_count,
            query_contract->block_shift,
            ii42_segment_pages_load_document_cow_object,
            &loader,
            extrema_out,
            extrema_count_out
        );
    }
    if (status != II42_OK)
    {
        ii42_document_cow_block_extrema_free(*extrema_out);
        *extrema_out = NULL;
        *extrema_count_out = 0;
        ii42_segment_pages_report_codec_error(
            "COW document-block materialization",
            status
        );
    }
}

bool
ii42_segment_pages_find_actionable_document(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    int64 now,
    ii42_document_cow_record *record_out
)
{
    return ii42_segment_pages_find_actionable_document_from(
        index_relation,
        root,
        manifest,
        0,
        now,
        record_out
    );
}

bool
ii42_segment_pages_find_actionable_document_from(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    uint64 first_document_slot,
    int64 now,
    ii42_document_cow_record *record_out
)
{
    ii42_document_cow_page_loader_context loader;
    bool found = false;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        record_out == NULL ||
        first_document_slot >= manifest->document_slot_count)
    {
        return false;
    }
    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_document_cow_find_actionable_external_from(
            &loader.root_object.ref,
            manifest->document_slot_count,
            first_document_slot,
            now,
            ii42_segment_pages_load_document_cow_object,
            &loader,
            record_out,
            &found
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW actionable document lookup",
            status
        );
    }
    return found;
}

static void
ii42_segment_pages_open_maintenance_term_cow(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    ii42_term_cow_page_loader_context *loader
)
{
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        loader == NULL || root->root_id != manifest->manifest_id ||
        (manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) == 0 ||
        (manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY) != 0)
    {
        ereport(ERROR, (errmsg("invalid ii42 maintenance COW root")));
    }
    status = ii42_segment_pages_open_term_cow(
        index_relation,
        &manifest->term_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        loader
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "maintenance COW term root",
            status
        );
    }
}

bool
ii42_segment_pages_term_cow_append_has_capacity(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_segment_payload *new_payload
)
{
    ii42_term_cow_page_loader_context loader;
    ii42_segment_payload_view payload_view;
    bool has_capacity = false;
    ii42_status status;

    if (new_payload == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW append capacity check")));
    }
    ii42_segment_pages_open_maintenance_term_cow(
        index_relation,
        root,
        manifest,
        &loader
    );
    ii42_segment_payload_as_view(new_payload, &payload_view);
    status = ii42_term_cow_append_has_capacity_external(
        &loader.root_object.ref,
        manifest->vocab_size,
        &payload_view,
        ii42_segment_pages_load_term_cow_object,
        &loader,
        &has_capacity
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW append capacity",
            status
        );
    }
    return has_capacity;
}

bool
ii42_segment_pages_find_term_extent_pressure(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    uint32 threshold,
    ii42_term_cow_record *record_out
)
{
    ii42_term_cow_page_loader_context loader;
    bool found = false;
    ii42_status status;

    if (record_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW pressure lookup")));
    }
    ii42_segment_pages_open_maintenance_term_cow(
        index_relation,
        root,
        manifest,
        &loader
    );
    status = ii42_term_cow_find_extent_pressure_external(
        &loader.root_object.ref,
        manifest->vocab_size,
        threshold,
        ii42_segment_pages_load_term_cow_object,
        &loader,
        record_out,
        &found
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW extent-pressure lookup",
            status
        );
    }
    return found;
}

bool
ii42_segment_pages_cow_replace_fold_safe(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    uint32 first_segment_index,
    const ii42_segment_payload *payloads,
    uint32 payload_count,
    uint32 *conflict_term_id_out
)
{
    ii42_term_cow_page_loader_context loader;
    ii42_segment_payload_view *payload_views;
    bool safe = false;
    ii42_status status;

    if (payloads == NULL || payload_count < 2 ||
        conflict_term_id_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW fold preflight")));
    }
    *conflict_term_id_out = UINT32_MAX;
    ii42_segment_pages_open_maintenance_term_cow(
        index_relation,
        root,
        manifest,
        &loader
    );
    payload_views = palloc0(
        (Size) payload_count * sizeof(*payload_views)
    );
    for (uint32 payload_index = 0;
         payload_index < payload_count;
         payload_index++)
    {
        ii42_segment_payload_as_view(
            &payloads[payload_index],
            &payload_views[payload_index]
        );
    }
    status = ii42_term_cow_replace_fold_preflight_external(
        &loader.root_object.ref,
        manifest,
        first_segment_index,
        payload_views,
        payload_count,
        ii42_segment_pages_load_term_cow_object,
        &loader,
        &safe,
        conflict_term_id_out
    );
    pfree(payload_views);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW replacement fold preflight",
            status
        );
    }
    return safe;
}

void
ii42_l0_storage_snapshot_init(ii42_l0_storage_snapshot *snapshot)
{
    if (snapshot != NULL)
    {
        memset(snapshot, 0, sizeof(*snapshot));
    }
}

void
ii42_l0_storage_snapshot_free(ii42_l0_storage_snapshot *snapshot)
{
    uint32 record_index;

    if (snapshot == NULL)
    {
        return;
    }
    for (record_index = 0;
         record_index < snapshot->record_count;
         record_index++)
    {
        if (snapshot->records[record_index].bytes != NULL)
        {
            pfree(snapshot->records[record_index].bytes);
        }
    }
    if (snapshot->records != NULL)
    {
        pfree(snapshot->records);
    }
    if (snapshot->page_blocks != NULL)
    {
        pfree(snapshot->page_blocks);
    }
    memset(snapshot, 0, sizeof(*snapshot));
}

static void
ii42_segment_pages_load_l0_frontier(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_active_l0_frontier *frontier,
    uint32 record_capacity,
    uint32 page_capacity,
    ii42_l0_storage_snapshot *snapshot
)
{
    uint32 *visited_blocks = NULL;
    uint8 *record_bytes = NULL;
    uint32 start_record_count;
    uint64 start_payload_bytes;
    uint64 expected_sequence;
    uint64 previous_page_max = 0;
    uint64 record_checksum = 0;
    uint32 record_bytes_expected = 0;
    uint32 record_bytes_used = 0;
    uint32 current_block;
    volatile Buffer active_buffer = InvalidBuffer;

    if (frontier->record_count == 0)
    {
        return;
    }
    if (snapshot->record_count > record_capacity ||
        frontier->record_count > record_capacity - snapshot->record_count ||
        snapshot->page_count > page_capacity ||
        frontier->page_count > page_capacity - snapshot->page_count ||
        snapshot->page_blocks == NULL ||
        frontier->payload_bytes >
            (uint64) frontier->page_count * BLCKSZ)
    {
        ereport(ERROR, (errmsg("ii42 linked L0 frontier is too large")));
    }

    visited_blocks = palloc(
        sizeof(*visited_blocks) * (Size) frontier->page_count
    );
    start_record_count = snapshot->record_count;
    start_payload_bytes = snapshot->payload_bytes;
    expected_sequence = frontier->min_sequence;
    current_block = frontier->head_block;

    PG_TRY();
    {
        for (uint32 page_index = 0;
             page_index < frontier->page_count;
             page_index++)
        {
            Page page;
            PageHeader postgres_header;
            const uint8 *content;
            const uint8 *payload;
            ii42_active_l0_page_header page_header;
            uint64 observed_min_sequence = 0;
            uint64 observed_max_sequence = 0;
            Size minimum_content;
            Size offset = 0;
            ii42_status status;

            if (current_block == 0 ||
                current_block == II42_ACTIVE_L0_NO_NEXT_BLOCK ||
                current_block >= root->published_block_high_watermark)
            {
                ereport(ERROR, (errmsg("invalid ii42 linked L0 block")));
            }
            for (uint32 visited_index = 0;
                 visited_index < page_index;
                 visited_index++)
            {
                if (visited_blocks[visited_index] == current_block)
                {
                    ereport(ERROR, (errmsg("cyclic ii42 linked L0 chain")));
                }
            }
            for (uint32 prior_index = 0;
                 prior_index < snapshot->page_count;
                 prior_index++)
            {
                if (snapshot->page_blocks[prior_index] == current_block)
                {
                    ereport(
                        ERROR,
                        (errmsg("overlapping ii42 linked L0 frontiers"))
                    );
                }
            }
            visited_blocks[page_index] = current_block;
            snapshot->page_blocks[
                snapshot->page_count + page_index
            ] = current_block;
            active_buffer = ReadBufferExtended(
                index_relation,
                MAIN_FORKNUM,
                current_block,
                RBM_NORMAL,
                NULL
            );
            LockBuffer(active_buffer, BUFFER_LOCK_SHARE);
            page = BufferGetPage(active_buffer);
            if (PageIsNew(page))
            {
                ereport(ERROR, (errmsg("empty ii42 linked L0 page")));
            }
            postgres_header = (PageHeader) page;
            content = (const uint8 *) PageGetContents(page);
            status = ii42_active_l0_page_header_deserialize(
                content,
                II42_ACTIVE_L0_PAGE_HEADER_SIZE,
                ii42_segment_page_content_bytes(),
                &page_header
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "linked L0 page header",
                    status
                );
            }
            minimum_content =
                MAXALIGN(SizeOfPageHeaderData) +
                II42_ACTIVE_L0_PAGE_HEADER_SIZE +
                page_header.used_bytes;
            if (postgres_header->pd_lower < minimum_content ||
                page_header.segment_id != frontier->segment_id ||
                page_header.ordinal != page_index ||
                page_header.min_sequence < frontier->min_sequence ||
                page_header.max_sequence > frontier->max_sequence ||
                (page_index == 0 &&
                 page_header.min_sequence != frontier->min_sequence) ||
                (page_index > 0 &&
                 (page_header.min_sequence < previous_page_max ||
                  page_header.min_sequence > previous_page_max + 1)))
            {
                ereport(ERROR, (errmsg("invalid ii42 linked L0 page order")));
            }
            payload = content + II42_ACTIVE_L0_PAGE_HEADER_SIZE;
            status = ii42_active_l0_page_payload_validate(
                &page_header,
                payload,
                page_header.used_bytes
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "linked L0 page payload",
                    status
                );
            }

            for (uint32 frame_index = 0;
                 frame_index < page_header.frame_count;
                 frame_index++)
            {
                ii42_l0_frame_header frame;
                bool is_start;
                bool is_end;

                if (offset > page_header.used_bytes ||
                    page_header.used_bytes - offset <
                        II42_L0_FRAME_HEADER_SIZE)
                {
                    ereport(ERROR, (errmsg("truncated ii42 L0 frame")));
                }
                status = ii42_l0_frame_header_deserialize(
                    payload + offset,
                    II42_L0_FRAME_HEADER_SIZE,
                    &frame
                );
                if (status != II42_OK)
                {
                    ii42_segment_pages_report_codec_error(
                        "linked L0 frame",
                        status
                    );
                }
                offset += II42_L0_FRAME_HEADER_SIZE;
                if (frame.fragment_bytes >
                    page_header.used_bytes - offset)
                {
                    ereport(ERROR, (errmsg("truncated ii42 L0 fragment")));
                }
                if (frame.sequence < page_header.min_sequence ||
                    frame.sequence > page_header.max_sequence)
                {
                    ereport(ERROR, (errmsg("invalid ii42 L0 frame sequence")));
                }
                if (observed_min_sequence == 0)
                {
                    observed_min_sequence = frame.sequence;
                }
                if (observed_max_sequence > frame.sequence)
                {
                    ereport(ERROR, (errmsg("unordered ii42 L0 frames")));
                }
                observed_max_sequence = frame.sequence;
                is_start =
                    (frame.flags & II42_L0_FRAME_FLAG_START) != 0;
                is_end =
                    (frame.flags & II42_L0_FRAME_FLAG_END) != 0;

                if (is_start)
                {
                    if (record_bytes != NULL ||
                        frame.sequence != expected_sequence ||
                        frame.record_bytes > frontier->payload_bytes ||
                        frame.record_bytes >
                            (uint64) frontier->page_count * BLCKSZ)
                    {
                        ereport(
                            ERROR,
                            (errmsg("invalid ii42 L0 record start"))
                        );
                    }
                    record_bytes = palloc(frame.record_bytes);
                    record_checksum = frame.record_checksum;
                    record_bytes_expected = frame.record_bytes;
                    record_bytes_used = 0;
                }
                if (record_bytes == NULL ||
                    frame.sequence != expected_sequence ||
                    frame.record_checksum != record_checksum ||
                    frame.record_bytes != record_bytes_expected ||
                    frame.fragment_offset != record_bytes_used)
                {
                    ereport(ERROR, (errmsg("invalid ii42 L0 fragment chain")));
                }
                memcpy(
                    record_bytes + record_bytes_used,
                    payload + offset,
                    frame.fragment_bytes
                );
                record_bytes_used += frame.fragment_bytes;
                offset += frame.fragment_bytes;

                if (is_end)
                {
                    ii42_l0_stored_record *stored;

                    if (record_bytes_used != record_bytes_expected ||
                        ii42_segment_blob_checksum(
                            record_bytes,
                            record_bytes_used
                        ) != record_checksum ||
                        snapshot->record_count >= record_capacity)
                    {
                        ereport(ERROR, (errmsg("invalid ii42 L0 record end")));
                    }
                    stored = &snapshot->records[snapshot->record_count];
                    status = ii42_l0_record_view_parse(
                        record_bytes,
                        record_bytes_used,
                        &stored->view
                    );
                    if (status != II42_OK ||
                        stored->view.sequence != expected_sequence ||
                        stored->view.document_slot >=
                            root->next_document_slot)
                    {
                        ii42_segment_pages_report_codec_error(
                            "linked L0 logical record",
                            status == II42_OK ? II42_ERR_FORMAT : status
                        );
                    }
                    stored->bytes = record_bytes;
                    stored->size = record_bytes_used;
                    snapshot->record_count++;
                    snapshot->payload_bytes += record_bytes_used;
                    record_bytes = NULL;
                    record_checksum = 0;
                    record_bytes_expected = 0;
                    record_bytes_used = 0;
                    expected_sequence++;
                }
            }
            if (offset != page_header.used_bytes ||
                observed_min_sequence != page_header.min_sequence ||
                observed_max_sequence != page_header.max_sequence)
            {
                ereport(ERROR, (errmsg("invalid ii42 L0 page closure")));
            }
            previous_page_max = page_header.max_sequence;
            if (page_index + 1 == frontier->page_count)
            {
                if (current_block != frontier->tail_block ||
                    page_header.next_block !=
                        II42_ACTIVE_L0_NO_NEXT_BLOCK)
                {
                    ereport(ERROR, (errmsg("invalid ii42 L0 chain tail")));
                }
            }
            else if (page_header.next_block ==
                         II42_ACTIVE_L0_NO_NEXT_BLOCK)
            {
                ereport(ERROR, (errmsg("truncated ii42 L0 page chain")));
            }
            current_block = page_header.next_block;
            UnlockReleaseBuffer(active_buffer);
            active_buffer = InvalidBuffer;
        }

        if (record_bytes != NULL ||
            snapshot->record_count - start_record_count !=
                frontier->record_count ||
            snapshot->payload_bytes - start_payload_bytes !=
                frontier->payload_bytes ||
            expected_sequence != frontier->max_sequence + 1)
        {
            ereport(ERROR, (errmsg("invalid ii42 linked L0 frontier")));
        }
        snapshot->page_count += frontier->page_count;
    }
    PG_FINALLY();
    {
        if (BufferIsValid(active_buffer))
        {
            UnlockReleaseBuffer(active_buffer);
        }
        if (record_bytes != NULL)
        {
            pfree(record_bytes);
        }
        pfree(visited_blocks);
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_load_l0_frontiers(
    Relation index_relation,
    const ii42_segment_read_root *root,
    bool include_pending,
    bool include_active,
    ii42_l0_storage_snapshot *snapshot_out
)
{
    ii42_l0_storage_snapshot snapshot;
    uint64 total_records;
    uint64 expected_payload_bytes;
    uint32 expected_page_count;
    ii42_status status;

    if (index_relation == NULL || root == NULL || snapshot_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 linked L0 snapshot load")));
    }
    status = ii42_segment_read_root_validate(root);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("read root", status);
    }
    total_records =
        (include_pending
            ? (uint64) root->pending_l0.record_count
            : 0) +
        (include_active
            ? (uint64) root->active_l0.record_count
            : 0);
    expected_page_count =
        (include_pending ? root->pending_l0.page_count : 0) +
        (include_active ? root->active_l0.page_count : 0);
    expected_payload_bytes =
        (include_pending ? root->pending_l0.payload_bytes : 0) +
        (include_active ? root->active_l0.payload_bytes : 0);
    if (total_records >
        (uint64) II42_ACTIVE_L0_MAX_RECORDS * 2)
    {
        ereport(ERROR, (errmsg("ii42 linked L0 record bound exceeded")));
    }

    ii42_l0_storage_snapshot_init(&snapshot);
    if (total_records > 0)
    {
        snapshot.records = palloc0(
            sizeof(*snapshot.records) * (Size) total_records
        );
    }
    if (expected_page_count > 0)
    {
        snapshot.page_blocks = palloc0(
            sizeof(*snapshot.page_blocks) * (Size) expected_page_count
        );
    }
    PG_TRY();
    {
        if (include_pending)
        {
            ii42_segment_pages_load_l0_frontier(
                index_relation,
                root,
                &root->pending_l0,
                (uint32) total_records,
                expected_page_count,
                &snapshot
            );
        }
        if (include_active)
        {
            ii42_segment_pages_load_l0_frontier(
                index_relation,
                root,
                &root->active_l0,
                (uint32) total_records,
                expected_page_count,
                &snapshot
            );
        }
        if (snapshot.record_count != total_records ||
            snapshot.page_count != expected_page_count ||
            snapshot.payload_bytes != expected_payload_bytes)
        {
            ereport(ERROR, (errmsg("invalid ii42 linked L0 snapshot")));
        }
        ii42_l0_storage_snapshot_free(snapshot_out);
        *snapshot_out = snapshot;
        ii42_l0_storage_snapshot_init(&snapshot);
    }
    PG_FINALLY();
    {
        ii42_l0_storage_snapshot_free(&snapshot);
    }
    PG_END_TRY();
}

void
ii42_segment_pages_load_l0_snapshot(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_l0_storage_snapshot *snapshot_out
)
{
    ii42_segment_pages_load_l0_frontiers(
        index_relation,
        root,
        true,
        true,
        snapshot_out
    );
}

void
ii42_segment_pages_load_pending_l0_snapshot(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_l0_storage_snapshot *snapshot_out
)
{
    ii42_segment_pages_load_l0_frontiers(
        index_relation,
        root,
        true,
        false,
        snapshot_out
    );
}

static void
ii42_segment_pages_validate_term_cow_closure(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest
)
{
    ii42_term_cow_page_loader_context loader;
    ii42_term_directory directory;
    ii42_segment_query_contract contract;
    uint32 *doc_frequencies = NULL;
    ii42_segment_object_ref *catalog_refs = NULL;
    ii42_term_cow_fold_state *fold_states = NULL;
    ii42_segment_storage_snapshot fold_snapshot;
    ii42_status status;

    if ((manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) == 0)
    {
        return;
    }
    ii42_term_directory_init(&directory);
    ii42_segment_query_contract_init(&contract);
    memset(&fold_snapshot, 0, sizeof(fold_snapshot));
    PG_TRY();
    {
        status = ii42_segment_pages_open_term_cow(
            index_relation,
            &manifest->term_directory,
            root->published_block_high_watermark,
            manifest->manifest_id,
            &loader
        );
        if (status == II42_OK)
        {
            status = ii42_term_cow_validate_external(
                &loader.root_object.ref,
                manifest->vocab_size,
                ii42_segment_pages_load_term_cow_object,
                &loader
            );
        }
        if (status == II42_OK)
        {
            status = ii42_term_cow_materialize_external(
                &loader.root_object.ref,
                manifest,
                ii42_segment_pages_load_term_cow_object,
                &loader,
                &directory,
                &doc_frequencies,
                &catalog_refs,
                &fold_states
            );
        }
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term-directory closure",
                status
            );
        }
        ii42_segment_pages_load_query_contract(
            index_relation,
            manifest,
            &contract
        );
        ii42_segment_pages_attach_query_vocabulary(
            index_relation,
            manifest,
            catalog_refs,
            &contract
        );
        fold_snapshot.root = *root;
        fold_snapshot.manifest = *manifest;
        fold_snapshot.term_fold_states = fold_states;
        fold_states = NULL;
        ii42_segment_pages_load_term_folds(
            index_relation,
            root,
            &fold_snapshot
        );
    }
    PG_FINALLY();
    {
        free(fold_states);
        ii42_segment_storage_snapshot_free_term_folds(
            &fold_snapshot
        );
        free(catalog_refs);
        free(doc_frequencies);
        ii42_segment_query_contract_free(&contract);
        ii42_term_directory_free(&directory);
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_validate_document_cow_closure(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest
)
{
    ii42_document_cow_page_loader_context loader;
    ii42_status status;

    if (manifest->document_slot_count == 0)
    {
        return;
    }
    status = ii42_segment_pages_open_document_cow(
        index_relation,
        &manifest->document_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_document_cow_validate_external(
            &loader.root_object.ref,
            manifest->document_slot_count,
            ii42_segment_pages_load_document_cow_object,
            &loader
        );
    }
    if (status == II42_OK &&
        loader.root_object.ref.live_document_count !=
            manifest->visible_document_count)
    {
        status = II42_ERR_FORMAT;
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW document-directory closure",
            status
        );
    }
}

static void
ii42_segment_pages_validate_lexicon_cow_closure(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest
)
{
    ii42_lexicon_cow_page_loader_context loader;
    ii42_status status;

    if ((manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP) == 0)
    {
        return;
    }
    status = ii42_segment_pages_open_lexicon_cow(
        index_relation,
        &manifest->lexicon_lookup,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_lexicon_cow_validate_external(
            &loader.root_object.ref,
            manifest->lexicon_hash_seed,
            manifest->vocab_size,
            ii42_segment_pages_load_lexicon_cow_object,
            &loader
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW lexical-lookup closure",
            status
        );
    }
}

typedef struct ii42_segment_reachability_context
{
    ii42_block_range_inventory *blocks;
    uint32 published_block_high_watermark;
} ii42_segment_reachability_context;

static bool
ii42_segment_pages_object_ref_absent(
    const ii42_segment_object_ref *ref
)
{
    static const ii42_segment_object_ref zero_ref = {0};

    return ref != NULL &&
        memcmp(ref, &zero_ref, sizeof(*ref)) == 0;
}

static ii42_status
ii42_segment_pages_inventory_add_object_ref(
    ii42_segment_reachability_context *context,
    const ii42_segment_object_ref *ref
)
{
    ii42_status status;

    if (context == NULL || ref == NULL)
    {
        return II42_ERR_INVALID;
    }
    if (ii42_segment_pages_object_ref_absent(ref))
    {
        return II42_OK;
    }
    status = ii42_segment_object_ref_validate(
        ref,
        context->published_block_high_watermark
    );
    if (status != II42_OK)
    {
        return status;
    }
    return ii42_block_range_inventory_add(
        context->blocks,
        ref->start_block,
        ref->page_count
    );
}

static ii42_status
ii42_segment_pages_inventory_term_object(
    void *context_pointer,
    const ii42_term_cow_object *object
)
{
    ii42_segment_reachability_context *context = context_pointer;
    ii42_segment_object_ref ref;
    ii42_status status;

    if (context == NULL || object == NULL)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_term_cow_ref_as_segment_object_ref(
        &object->ref,
        &ref
    );
    if (status != II42_OK)
    {
        return status;
    }
    status = ii42_segment_pages_inventory_add_object_ref(context, &ref);
    if (status != II42_OK ||
        object->ref.kind != II42_TERM_COW_OBJECT_LEAF)
    {
        return status;
    }

    for (uint32 record_index = 0;
         record_index < object->value.leaf.record_count;
         record_index++)
    {
        const ii42_term_cow_record *record =
            &object->value.leaf.records[record_index];
        const ii42_segment_object_ref *refs[4] = {
            &record->lexical_catalog,
            &record->neutral_fold,
            &record->neutral_minor_fold,
            &record->impact_fold
        };

        for (size_t ref_index = 0; ref_index < 4; ref_index++)
        {
            status = ii42_segment_pages_inventory_add_object_ref(
                context,
                refs[ref_index]
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
    }
    return II42_OK;
}

static ii42_status
ii42_segment_pages_inventory_document_object(
    void *context_pointer,
    const ii42_document_cow_object *object
)
{
    ii42_segment_reachability_context *context = context_pointer;
    ii42_segment_object_ref ref;
    ii42_status status;

    if (context == NULL || object == NULL)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_document_cow_ref_as_segment_object_ref(
        &object->ref,
        &ref
    );
    if (status != II42_OK)
    {
        return status;
    }
    return ii42_segment_pages_inventory_add_object_ref(context, &ref);
}

static ii42_status
ii42_segment_pages_inventory_lexicon_object(
    void *context_pointer,
    const ii42_lexicon_cow_object *object
)
{
    ii42_segment_reachability_context *context = context_pointer;
    ii42_segment_object_ref ref;
    ii42_status status;

    if (context == NULL || object == NULL)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_lexicon_cow_ref_as_segment_object_ref(
        &object->ref,
        &ref
    );
    if (status != II42_OK)
    {
        return status;
    }
    return ii42_segment_pages_inventory_add_object_ref(context, &ref);
}

static ii42_status
ii42_segment_pages_inventory_l0_frontier(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_active_l0_frontier *frontier,
    ii42_block_range_inventory *blocks
)
{
    uint32 *visited_blocks = NULL;
    uint32 current_block;
    volatile Buffer buffer = InvalidBuffer;
    ii42_status result = II42_OK;

    if (frontier->record_count == 0)
    {
        return II42_OK;
    }
    visited_blocks = palloc(
        sizeof(*visited_blocks) * (Size) frontier->page_count
    );
    current_block = frontier->head_block;
    PG_TRY();
    {
        for (uint32 page_index = 0;
             page_index < frontier->page_count;
             page_index++)
        {
            Page page;
            const uint8 *content;
            ii42_active_l0_page_header page_header;

            if (current_block == 0 ||
                current_block == II42_ACTIVE_L0_NO_NEXT_BLOCK ||
                current_block >= root->published_block_high_watermark)
            {
                result = II42_ERR_FORMAT;
                break;
            }
            for (uint32 visited_index = 0;
                 visited_index < page_index;
                 visited_index++)
            {
                if (visited_blocks[visited_index] == current_block)
                {
                    result = II42_ERR_FORMAT;
                    break;
                }
            }
            if (result != II42_OK)
            {
                break;
            }
            visited_blocks[page_index] = current_block;
            buffer = ReadBufferExtended(
                index_relation,
                MAIN_FORKNUM,
                current_block,
                RBM_NORMAL,
                NULL
            );
            LockBuffer(buffer, BUFFER_LOCK_SHARE);
            page = BufferGetPage(buffer);
            if (PageIsNew(page))
            {
                result = II42_ERR_FORMAT;
            }
            else
            {
                content = (const uint8 *) PageGetContents(page);
                result = ii42_active_l0_page_header_deserialize(
                    content,
                    II42_ACTIVE_L0_PAGE_HEADER_SIZE,
                    ii42_segment_page_content_bytes(),
                    &page_header
                );
            }
            if (result == II42_OK &&
                (page_header.segment_id != frontier->segment_id ||
                 page_header.ordinal != page_index))
            {
                result = II42_ERR_FORMAT;
            }
            if (result == II42_OK)
            {
                result = ii42_block_range_inventory_add(
                    blocks,
                    current_block,
                    1
                );
            }
            if (result == II42_OK &&
                page_index + 1 == frontier->page_count &&
                (current_block != frontier->tail_block ||
                 page_header.next_block !=
                    II42_ACTIVE_L0_NO_NEXT_BLOCK))
            {
                result = II42_ERR_FORMAT;
            }
            if (result == II42_OK &&
                page_index + 1 < frontier->page_count &&
                page_header.next_block ==
                    II42_ACTIVE_L0_NO_NEXT_BLOCK)
            {
                result = II42_ERR_FORMAT;
            }
            if (result == II42_OK)
            {
                current_block = page_header.next_block;
            }
            UnlockReleaseBuffer(buffer);
            buffer = InvalidBuffer;
            if (result != II42_OK)
            {
                break;
            }
        }
    }
    PG_FINALLY();
    {
        if (BufferIsValid(buffer))
        {
            UnlockReleaseBuffer(buffer);
        }
        pfree(visited_blocks);
    }
    PG_END_TRY();
    return result;
}

void
ii42_segment_reachability_inventory_init(
    ii42_segment_reachability_inventory *inventory
)
{
    if (inventory != NULL)
    {
        memset(inventory, 0, sizeof(*inventory));
        ii42_block_range_inventory_init(&inventory->blocks);
    }
}

void
ii42_segment_reachability_inventory_free(
    ii42_segment_reachability_inventory *inventory
)
{
    if (inventory == NULL)
    {
        return;
    }
    ii42_block_range_inventory_free(&inventory->blocks);
    memset(inventory, 0, sizeof(*inventory));
}

void
ii42_segment_pages_inventory_reachable(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    ii42_segment_reachability_inventory *inventory_out
)
{
    ii42_segment_reachability_inventory inventory;
    ii42_segment_reachability_context context;
    ii42_term_cow_page_loader_context term_loader;
    ii42_document_cow_page_loader_context document_loader;
    ii42_lexicon_cow_page_loader_context lexicon_loader;
    BlockNumber physical_blocks;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        inventory_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 reachability inventory")));
    }
    physical_blocks = RelationGetNumberOfBlocks(index_relation);
    if (physical_blocks < root->published_block_high_watermark)
    {
        ereport(ERROR, (errmsg("ii42 segment relation is truncated")));
    }
    status = ii42_segment_read_root_validate(root);
    if (status == II42_OK)
    {
        status = ii42_segment_manifest_validate_published(
            manifest,
            &root->manifest,
            root->published_block_high_watermark
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "reachability root",
            status
        );
    }

    ii42_segment_reachability_inventory_init(&inventory);
    context.blocks = &inventory.blocks;
    context.published_block_high_watermark =
        root->published_block_high_watermark;
    PG_TRY();
    {
        status = ii42_block_range_inventory_add(
            &inventory.blocks,
            0,
            1
        );
        if (status == II42_OK)
        {
            status = ii42_segment_pages_inventory_add_object_ref(
                &context,
                &root->manifest
            );
        }
        if (status == II42_OK)
        {
            const ii42_segment_object_ref *refs[6] = {
                &manifest->query_contract,
                &manifest->term_directory,
                &manifest->neutral_fold,
                &manifest->impact_fold,
                &manifest->document_directory,
                &manifest->lexicon_lookup
            };

            for (size_t ref_index = 0; ref_index < 6; ref_index++)
            {
                status = ii42_segment_pages_inventory_add_object_ref(
                    &context,
                    refs[ref_index]
                );
                if (status != II42_OK)
                {
                    break;
                }
            }
        }
        for (uint32 segment_index = 0;
             status == II42_OK &&
             segment_index < manifest->segment_count;
             segment_index++)
        {
            ii42_segment_object_ref payload_ref;

            status = ii42_segment_descriptor_payload_ref(
                manifest,
                &manifest->segments[segment_index],
                &payload_ref
            );
            if (status == II42_OK)
            {
                status = ii42_segment_pages_inventory_add_object_ref(
                    &context,
                    &payload_ref
                );
            }
        }
        if (status == II42_OK &&
            (manifest->flags &
             II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) != 0)
        {
            status = ii42_segment_pages_open_term_cow(
                index_relation,
                &manifest->term_directory,
                root->published_block_high_watermark,
                manifest->manifest_id,
                &term_loader
            );
            if (status == II42_OK)
            {
                status = ii42_term_cow_visit_external(
                    &term_loader.root_object.ref,
                    manifest->vocab_size,
                    ii42_segment_pages_load_term_cow_object,
                    &term_loader,
                    ii42_segment_pages_inventory_term_object,
                    &context
                );
            }
        }
        if (status == II42_OK && manifest->document_slot_count > 0)
        {
            status = ii42_segment_pages_open_document_cow(
                index_relation,
                &manifest->document_directory,
                root->published_block_high_watermark,
                manifest->manifest_id,
                &document_loader
            );
            if (status == II42_OK)
            {
                status = ii42_document_cow_visit_external(
                    &document_loader.root_object.ref,
                    manifest->document_slot_count,
                    ii42_segment_pages_load_document_cow_object,
                    &document_loader,
                    ii42_segment_pages_inventory_document_object,
                    &context
                );
            }
        }
        if (status == II42_OK &&
            (manifest->flags &
             II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP) != 0)
        {
            status = ii42_segment_pages_open_lexicon_cow(
                index_relation,
                &manifest->lexicon_lookup,
                root->published_block_high_watermark,
                manifest->manifest_id,
                &lexicon_loader
            );
            if (status == II42_OK)
            {
                status = ii42_lexicon_cow_visit_external(
                    &lexicon_loader.root_object.ref,
                    manifest->lexicon_hash_seed,
                    manifest->vocab_size,
                    ii42_segment_pages_load_lexicon_cow_object,
                    &lexicon_loader,
                    ii42_segment_pages_inventory_lexicon_object,
                    &context
                );
            }
        }
        if (status == II42_OK)
        {
            status = ii42_segment_pages_inventory_l0_frontier(
                index_relation,
                root,
                &root->pending_l0,
                &inventory.blocks
            );
        }
        if (status == II42_OK)
        {
            status = ii42_segment_pages_inventory_l0_frontier(
                index_relation,
                root,
                &root->active_l0,
                &inventory.blocks
            );
        }
        if (status == II42_OK)
        {
            status = ii42_block_range_inventory_finalize(
                &inventory.blocks,
                root->published_block_high_watermark
            );
        }
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "reachability closure",
                status
            );
        }
        inventory.physical_block_count = physical_blocks;
        inventory.trailing_unpublished_block_count =
            physical_blocks - root->published_block_high_watermark;
        *inventory_out = inventory;
        memset(&inventory, 0, sizeof(inventory));
    }
    PG_FINALLY();
    {
        ii42_segment_reachability_inventory_free(&inventory);
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_load_sealed_manifest_internal(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_manifest *manifest_out,
    bool validate_term_closure
)
{
    uint8 *bytes;
    Size size;
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 sealed manifest load")));
    }
    status = ii42_segment_read_root_validate(root);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("read root", status);
    }
    bytes = ii42_segment_pages_read(
        index_relation,
        &root->manifest,
        &size
    );
    status = ii42_segment_manifest_deserialize(
        bytes,
        size,
        manifest_out
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("manifest", status);
    }
    status = ii42_segment_manifest_validate_published(
        manifest_out,
        &root->manifest,
        root->published_block_high_watermark
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "published manifest closure",
            status
        );
    }
    if (validate_term_closure)
    {
        ii42_segment_pages_validate_term_cow_closure(
            index_relation,
            root,
            manifest_out
        );
        ii42_segment_pages_validate_document_cow_closure(
            index_relation,
            root,
            manifest_out
        );
        ii42_segment_pages_validate_lexicon_cow_closure(
            index_relation,
            root,
            manifest_out
        );
    }
}

void
ii42_segment_pages_load_sealed_manifest(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_manifest *manifest_out
)
{
    ii42_segment_pages_load_sealed_manifest_internal(
        index_relation,
        root,
        manifest_out,
        true
    );
}

void
ii42_segment_pages_load_maintenance_manifest(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_manifest *manifest_out
)
{
    ii42_segment_pages_load_sealed_manifest_internal(
        index_relation,
        root,
        manifest_out,
        false
    );
}

void
ii42_segment_pages_load_query_contract(
    Relation index_relation,
    const ii42_segment_manifest *manifest,
    ii42_segment_query_contract *contract
)
{
    uint8 *bytes;
    Size size;
    ii42_status status;

    bytes = ii42_segment_pages_read(
        index_relation,
        &manifest->query_contract,
        &size
    );
    status = ii42_segment_query_contract_deserialize(
        bytes,
        size,
        manifest,
        contract
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "query contract",
            status
        );
    }
}

static void
ii42_segment_pages_validate_block_contract(
    const ii42_segment_storage_snapshot *snapshot
)
{
    uint32 block_shift = snapshot->query_contract.block_shift;

    if (block_shift == 0 || block_shift >= 32)
    {
        ereport(ERROR, (errmsg("invalid ii42 posting block contract")));
    }
    for (uint32 segment_index = 0;
         segment_index < snapshot->manifest.segment_count;
         segment_index++)
    {
        if (snapshot->payloads[segment_index].block_shift !=
            block_shift)
        {
            ereport(
                ERROR,
                (errmsg("ii42 segment posting block contract mismatch"))
            );
        }
    }
    for (uint32 bundle_index = 0;
         bundle_index < snapshot->term_fold_bundle_count;
         bundle_index++)
    {
        if (snapshot->term_fold_bundles[bundle_index].block_shift !=
            block_shift)
        {
            ereport(
                ERROR,
                (errmsg("ii42 fold posting block contract mismatch"))
            );
        }
    }
}

static void
ii42_segment_pages_initialize_empty_directory(
    const ii42_segment_manifest *manifest,
    ii42_term_directory *directory
)
{
    if (manifest->segment_count != 0 ||
        (manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY) != 0)
    {
        ereport(ERROR, (errmsg("invalid empty ii42 term directory")));
    }
    directory->vocab_size = manifest->vocab_size;
    directory->term_offsets = calloc(
        (size_t) manifest->vocab_size + 1,
        sizeof(*directory->term_offsets)
    );
    if (directory->term_offsets == NULL)
    {
        ereport(ERROR, (errcode(ERRCODE_OUT_OF_MEMORY),
                        errmsg("out of memory")));
    }
}

void
ii42_segment_pages_load_term_directory(
    Relation index_relation,
    const ii42_segment_manifest *manifest,
    ii42_term_directory *directory
)
{
    uint8 *bytes;
    Size size;
    ii42_status status;

    if ((manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) != 0)
    {
        ereport(
            ERROR,
            (errmsg(
                "COW ii42 term directory requires root-aware loading"
            ))
        );
    }
    if ((manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY) == 0)
    {
        ii42_segment_pages_initialize_empty_directory(
            manifest,
            directory
        );
        return;
    }
    bytes = ii42_segment_pages_read(
        index_relation,
        &manifest->term_directory,
        &size
    );
    status = ii42_term_directory_deserialize(
        bytes,
        size,
        manifest,
        directory
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "term directory",
            status
        );
    }
}

void
ii42_segment_pages_load_term_accelerator(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    ii42_term_directory *directory,
    uint32 **doc_frequencies_out,
    ii42_segment_object_ref **lexical_catalog_refs_out,
    ii42_term_cow_fold_state **fold_states_out
)
{
    ii42_term_cow_page_loader_context loader;
    ii42_status status;

    if (doc_frequencies_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 term accelerator load")));
    }
    *doc_frequencies_out = NULL;
    if (lexical_catalog_refs_out != NULL)
    {
        *lexical_catalog_refs_out = NULL;
    }
    if (fold_states_out != NULL)
    {
        *fold_states_out = NULL;
    }
    if ((manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) == 0)
    {
        ii42_segment_pages_load_term_directory(
            index_relation,
            manifest,
            directory
        );
        return;
    }

    status = ii42_segment_pages_open_term_cow(
        index_relation,
        &manifest->term_directory,
        root->published_block_high_watermark,
        manifest->manifest_id,
        &loader
    );
    if (status == II42_OK)
    {
        status = ii42_term_cow_materialize_external(
            &loader.root_object.ref,
            manifest,
            ii42_segment_pages_load_term_cow_object,
            &loader,
            directory,
            doc_frequencies_out,
            lexical_catalog_refs_out,
            fold_states_out
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW term accelerator",
            status
        );
    }
}

static void
ii42_segment_pages_attach_query_vocabulary(
    Relation index_relation,
    const ii42_segment_manifest *manifest,
    const ii42_segment_object_ref *catalog_refs,
    ii42_segment_query_contract *contract
)
{
    bool has_vocabulary;
    uint32 term_id = 0;

    if (index_relation == NULL || manifest == NULL || contract == NULL ||
        contract->vocab_size != manifest->vocab_size)
    {
        ereport(ERROR, (errmsg("invalid ii42 lexical catalog attach")));
    }
    has_vocabulary =
        (contract->flags & II42_QUERY_CONTRACT_FLAG_VOCABULARY) != 0;
    if (!has_vocabulary)
    {
        if (catalog_refs != NULL)
        {
            for (term_id = 0;
                 term_id < manifest->vocab_size;
                 term_id++)
            {
                if (!ii42_segment_object_ref_is_zero(
                        &catalog_refs[term_id]))
                {
                    ereport(
                        ERROR,
                        (errmsg("unexpected ii42 lexical catalog"))
                    );
                }
            }
        }
        return;
    }
    if (catalog_refs == NULL || contract->vocab != NULL)
    {
        ereport(ERROR, (errmsg("missing ii42 lexical catalog")));
    }
    contract->vocab = calloc(
        contract->vocab_size,
        sizeof(*contract->vocab)
    );
    if (contract->vocab == NULL)
    {
        ereport(ERROR, (errcode(ERRCODE_OUT_OF_MEMORY),
                        errmsg("out of memory")));
    }
    while (term_id < contract->vocab_size)
    {
        const ii42_segment_object_ref *ref = &catalog_refs[term_id];
        ii42_lexical_catalog catalog;
        uint8 *bytes;
        Size size;
        ii42_status status;

        if (ii42_segment_object_ref_is_zero(ref) ||
            ref->object_kind != II42_SEGMENT_OBJECT_LEXICAL_CATALOG ||
            ref->owner_manifest_id > manifest->manifest_id)
        {
            ereport(ERROR, (errmsg("invalid ii42 lexical catalog ref")));
        }
        bytes = ii42_segment_pages_read(index_relation, ref, &size);
        ii42_lexical_catalog_init(&catalog);
        status = ii42_lexical_catalog_deserialize(
            bytes,
            size,
            ref->owner_manifest_id,
            &catalog
        );
        pfree(bytes);
        if (status == II42_OK &&
            (catalog.first_term_id != term_id ||
             catalog.term_count >
                contract->vocab_size - term_id))
        {
            status = II42_ERR_FORMAT;
        }
        if (status == II42_OK)
        {
            for (uint32 catalog_index = 0;
                 catalog_index < catalog.term_count;
                 catalog_index++)
            {
                uint32 catalog_term_id = term_id + catalog_index;

                if (!ii42_segment_object_refs_equal(
                        ref,
                        &catalog_refs[catalog_term_id]))
                {
                    status = II42_ERR_FORMAT;
                    break;
                }
                contract->vocab[catalog_term_id] =
                    catalog.terms[catalog_index];
                catalog.terms[catalog_index] = NULL;
            }
        }
        if (status != II42_OK)
        {
            ii42_lexical_catalog_free(&catalog);
            ii42_segment_pages_report_codec_error(
                "lexical catalog",
                status
            );
        }
        term_id += catalog.term_count;
        ii42_lexical_catalog_free(&catalog);
    }
}

void
ii42_segment_pages_load_query_vocabulary(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    ii42_segment_query_contract *contract
)
{
    ii42_term_directory directory;
    uint32 *doc_frequencies = NULL;
    ii42_segment_object_ref *catalog_refs = NULL;

    ii42_term_directory_init(&directory);
    PG_TRY();
    {
        ii42_segment_pages_load_term_accelerator(
            index_relation,
            root,
            manifest,
            &directory,
            &doc_frequencies,
            &catalog_refs,
            NULL
        );
        ii42_segment_pages_attach_query_vocabulary(
            index_relation,
            manifest,
            catalog_refs,
            contract
        );
    }
    PG_FINALLY();
    {
        free(catalog_refs);
        free(doc_frequencies);
        ii42_term_directory_free(&directory);
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_validate_optional_object(
    Relation index_relation,
    uint32 manifest_flags,
    uint32 required_flag,
    const ii42_segment_object_ref *ref
)
{
    uint8 *bytes;
    Size size;

    if ((manifest_flags & required_flag) == 0)
    {
        return;
    }
    bytes = ii42_segment_pages_read(index_relation, ref, &size);
    pfree(bytes);
}

void
ii42_segment_pages_free_payloads(
    ii42_segment_payload *payloads,
    uint32 payload_count
)
{
    uint32 payload_index;

    if (payloads == NULL)
    {
        return;
    }
    for (payload_index = 0;
         payload_index < payload_count;
         payload_index++)
    {
        ii42_segment_payload_free(&payloads[payload_index]);
    }
    pfree(payloads);
}

void
ii42_segment_pages_load_payload_range(
    Relation index_relation,
    const ii42_segment_manifest *manifest,
    uint32 first_segment_index,
    uint32 segment_count,
    ii42_segment_payload **payloads_out
)
{
    ii42_segment_payload *payloads = NULL;
    ii42_status status;
    uint32 payload_index;

    if (index_relation == NULL || manifest == NULL ||
        payloads_out == NULL ||
        first_segment_index > manifest->segment_count ||
        segment_count >
            manifest->segment_count - first_segment_index)
    {
        ereport(ERROR, (errmsg("invalid ii42 payload range load")));
    }
    *payloads_out = NULL;
    status = ii42_segment_manifest_validate(manifest);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "payload range manifest",
            status
        );
    }
    if (segment_count == 0)
    {
        return;
    }
    payloads = palloc0(
        (Size) segment_count * sizeof(*payloads)
    );
    for (payload_index = 0;
         payload_index < segment_count;
         payload_index++)
    {
        ii42_segment_payload_init(&payloads[payload_index]);
    }

    PG_TRY();
    {
        for (payload_index = 0;
             payload_index < segment_count;
             payload_index++)
        {
            uint32 segment_index =
                first_segment_index + payload_index;
            const ii42_segment_descriptor *descriptor =
                &manifest->segments[segment_index];
            ii42_segment_object_ref ref;
            uint8 *bytes;
            Size size;

            status = ii42_segment_descriptor_payload_ref(
                manifest,
                descriptor,
                &ref
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "segment payload reference",
                    status
                );
            }
            bytes = ii42_segment_pages_read(
                index_relation,
                &ref,
                &size
            );
            status = ii42_segment_payload_deserialize(
                bytes,
                size,
                manifest,
                descriptor,
                &payloads[payload_index]
            );
            pfree(bytes);
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "segment payload",
                    status
                );
            }
        }
        *payloads_out = payloads;
    }
    PG_CATCH();
    {
        ii42_segment_pages_free_payloads(
            payloads,
            segment_count
        );
        PG_RE_THROW();
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_load_payloads(
    Relation index_relation,
    ii42_segment_storage_snapshot *snapshot
)
{
    uint32 segment_index;

    if (snapshot->manifest.segment_count == 0)
    {
        return;
    }
    ii42_segment_pages_load_payload_range(
        index_relation,
        &snapshot->manifest,
        0,
        snapshot->manifest.segment_count,
        &snapshot->payloads
    );
    snapshot->payload_views = palloc0(
        (Size) snapshot->manifest.segment_count *
        sizeof(*snapshot->payload_views)
    );

    for (segment_index = 0;
         segment_index < snapshot->manifest.segment_count;
         segment_index++)
    {
        ii42_segment_payload_as_view(
            &snapshot->payloads[segment_index],
            &snapshot->payload_views[segment_index]
        );
    }
}

typedef struct ii42_segment_fold_ref_entry
{
    ii42_segment_object_ref ref;
    uint32 term_id;
    bool minor;
} ii42_segment_fold_ref_entry;

static int
ii42_segment_compare_fold_ref_entries(
    const void *left_pointer,
    const void *right_pointer
)
{
    const ii42_segment_fold_ref_entry *left = left_pointer;
    const ii42_segment_fold_ref_entry *right = right_pointer;

#define II42_COMPARE_FOLD_REF_FIELD(field_name)                         \
    do                                                                 \
    {                                                                  \
        if (left->ref.field_name != right->ref.field_name)             \
        {                                                              \
            return left->ref.field_name < right->ref.field_name        \
                ? -1                                                   \
                : 1;                                                   \
        }                                                              \
    } while (0)

    II42_COMPARE_FOLD_REF_FIELD(object_kind);
    II42_COMPARE_FOLD_REF_FIELD(start_block);
    II42_COMPARE_FOLD_REF_FIELD(page_count);
    II42_COMPARE_FOLD_REF_FIELD(object_id);
    II42_COMPARE_FOLD_REF_FIELD(owner_manifest_id);
    II42_COMPARE_FOLD_REF_FIELD(object_bytes);
    II42_COMPARE_FOLD_REF_FIELD(object_checksum);
#undef II42_COMPARE_FOLD_REF_FIELD

    if (left->term_id != right->term_id)
    {
        return left->term_id < right->term_id ? -1 : 1;
    }
    if (left->minor != right->minor)
    {
        return left->minor ? 1 : -1;
    }
    return 0;
}

static ii42_status
ii42_segment_pages_read_fold_bundle(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_segment_object_ref *ref,
    ii42_segment_object_kind expected_kind,
    ii42_term_fold_bundle *bundle_out
)
{
    uint8 *bytes;
    Size size = 0;
    ii42_status status;

    if (ref->object_kind != expected_kind ||
        ref->owner_manifest_id > manifest->manifest_id ||
        ii42_segment_object_ref_validate(
            ref,
            root->published_block_high_watermark
        ) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }
    bytes = ii42_segment_pages_read(index_relation, ref, &size);
    status = ii42_term_fold_bundle_deserialize(
        bytes,
        size,
        bundle_out
    );
    pfree(bytes);
    if (status != II42_OK)
    {
        return status;
    }
    if (bundle_out->object_kind != expected_kind ||
        bundle_out->owner_manifest_id != ref->owner_manifest_id)
    {
        ii42_term_fold_bundle_free(bundle_out);
        return II42_ERR_FORMAT;
    }
    return II42_OK;
}

void
ii42_segment_pages_load_neutral_fold_bundle(
    Relation index_relation,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_segment_object_ref *ref,
    ii42_term_fold_bundle *bundle_out
)
{
    ii42_status status;

    if (index_relation == NULL || root == NULL || manifest == NULL ||
        ref == NULL || bundle_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 neutral fold load")));
    }
    status = ii42_segment_pages_read_fold_bundle(
        index_relation,
        root,
        manifest,
        ref,
        II42_SEGMENT_OBJECT_NEUTRAL_FOLD,
        bundle_out
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "neutral term fold bundle",
            status
        );
    }
}

static ii42_status
ii42_segment_collect_fold_entries(
    const ii42_term_cow_fold_state *states,
    uint32 vocab_size,
    bool impact,
    ii42_segment_fold_ref_entry **entries_out,
    uint32 *entry_count_out
)
{
    ii42_segment_fold_ref_entry *entries = NULL;
    uint32 entry_count = 0;

    if (states == NULL || entries_out == NULL ||
        entry_count_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *entries_out = NULL;
    *entry_count_out = 0;
    for (uint32 term_id = 0; term_id < vocab_size; term_id++)
    {
        uint64 coverage = impact
            ? states[term_id].impact_coverage
            : states[term_id].neutral_coverage;

        if (coverage != 0)
        {
            entry_count++;
        }
        if (!impact && states[term_id].neutral_minor_coverage != 0)
        {
            entry_count++;
        }
    }
    if (entry_count == 0)
    {
        return II42_OK;
    }
    entries = calloc(entry_count, sizeof(*entries));
    if (entries == NULL)
    {
        return II42_ERR_NOMEM;
    }
    entry_count = 0;
    for (uint32 term_id = 0; term_id < vocab_size; term_id++)
    {
        uint64 coverage = impact
            ? states[term_id].impact_coverage
            : states[term_id].neutral_coverage;

        if (coverage == 0)
        {
            continue;
        }
        entries[entry_count].ref = impact
            ? states[term_id].impact_ref
            : states[term_id].neutral_ref;
        entries[entry_count].term_id = term_id;
        entries[entry_count].minor = false;
        entry_count++;
        if (!impact && states[term_id].neutral_minor_coverage != 0)
        {
            entries[entry_count].ref =
                states[term_id].neutral_minor_ref;
            entries[entry_count].term_id = term_id;
            entries[entry_count].minor = true;
            entry_count++;
        }
    }
    qsort(
        entries,
        entry_count,
        sizeof(*entries),
        ii42_segment_compare_fold_ref_entries
    );
    *entries_out = entries;
    *entry_count_out = entry_count;
    return II42_OK;
}

static uint32
ii42_segment_fold_group_count(
    const ii42_segment_fold_ref_entry *entries,
    uint32 entry_count
)
{
    uint32 group_count = 0;

    for (uint32 entry_index = 0;
         entry_index < entry_count;
         entry_index++)
    {
        if (entry_index == 0 ||
            !ii42_segment_object_refs_equal(
                &entries[entry_index - 1].ref,
                &entries[entry_index].ref
            ))
        {
            group_count++;
        }
    }
    return group_count;
}

static bool
ii42_segment_impact_fold_state_eligible(
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_term_cow_fold_state *state
)
{
    uint64 effective_coverage;

    if (root->active_l0.record_count != 0 ||
        root->pending_l0.record_count != 0)
    {
        return false;
    }
    effective_coverage = state->neutral_minor_coverage != 0
        ? state->neutral_minor_coverage
        : state->neutral_coverage;
    return effective_coverage != 0 &&
        state->impact_coverage == effective_coverage &&
        state->impact_statistics_epoch == manifest->statistics_epoch;
}

static uint32
ii42_segment_eligible_impact_group_count(
    const ii42_segment_fold_ref_entry *entries,
    uint32 entry_count,
    const ii42_segment_read_root *root,
    const ii42_segment_manifest *manifest,
    const ii42_term_cow_fold_state *states
)
{
    uint32 group_count = 0;
    uint32 entry_index = 0;

    while (entry_index < entry_count)
    {
        uint32 group_end = entry_index + 1;
        bool eligible = true;

        while (group_end < entry_count &&
               ii42_segment_object_refs_equal(
                    &entries[entry_index].ref,
                    &entries[group_end].ref
               ))
        {
            group_end++;
        }
        for (uint32 group_index = entry_index;
             group_index < group_end;
             group_index++)
        {
            if (!ii42_segment_impact_fold_state_eligible(
                    root,
                    manifest,
                    &states[entries[group_index].term_id]
                ))
            {
                eligible = false;
                break;
            }
        }
        if (eligible)
        {
            group_count++;
        }
        entry_index = group_end;
    }
    return group_count;
}

static void
ii42_segment_pages_load_term_folds(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_storage_snapshot *snapshot
)
{
    ii42_segment_fold_ref_entry *neutral_entries = NULL;
    ii42_segment_fold_ref_entry *impact_entries = NULL;
    uint32 neutral_entry_count = 0;
    uint32 impact_entry_count = 0;
    uint32 entry_index = 0;
    uint32 neutral_bundle_count;
    uint32 impact_bundle_count;
    uint32 bundle_count = 0;
    uint32 bundle_index = 0;
    ii42_status status = II42_OK;

    if (snapshot->term_fold_states == NULL)
    {
        return;
    }
    status = ii42_segment_collect_fold_entries(
        snapshot->term_fold_states,
        snapshot->manifest.vocab_size,
        false,
        &neutral_entries,
        &neutral_entry_count
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "neutral fold catalog",
            status
        );
    }
    status = ii42_segment_collect_fold_entries(
        snapshot->term_fold_states,
        snapshot->manifest.vocab_size,
        true,
        &impact_entries,
        &impact_entry_count
    );
    if (status != II42_OK)
    {
        free(neutral_entries);
        ii42_segment_pages_report_codec_error(
            "impact fold catalog",
            status
        );
    }
    neutral_bundle_count = ii42_segment_fold_group_count(
        neutral_entries,
        neutral_entry_count
    );
    impact_bundle_count =
        ii42_segment_eligible_impact_group_count(
            impact_entries,
            impact_entry_count,
            root,
            &snapshot->manifest,
            snapshot->term_fold_states
        );
    bundle_count = neutral_bundle_count + impact_bundle_count;
    if (bundle_count > 0)
    {
        snapshot->term_fold_bundles = calloc(
            bundle_count,
            sizeof(*snapshot->term_fold_bundles)
        );
        snapshot->term_fold_plans = calloc(
            snapshot->manifest.vocab_size,
            sizeof(*snapshot->term_fold_plans)
        );
        if (snapshot->term_fold_bundles == NULL ||
            snapshot->term_fold_plans == NULL)
        {
            free(impact_entries);
            free(neutral_entries);
            ii42_segment_pages_report_codec_error(
                "term fold attachment",
                II42_ERR_NOMEM
            );
        }
        snapshot->term_fold_bundle_count = bundle_count;
    }

    while (entry_index < neutral_entry_count)
    {
        uint32 group_end = entry_index + 1;
        uint32 run_index = 0;
        ii42_term_fold_bundle *bundle =
            &snapshot->term_fold_bundles[bundle_index];

        while (group_end < neutral_entry_count &&
               ii42_segment_object_refs_equal(
                    &neutral_entries[entry_index].ref,
                    &neutral_entries[group_end].ref
               ))
        {
            group_end++;
        }
        status = ii42_segment_pages_read_fold_bundle(
            index_relation,
            root,
            &snapshot->manifest,
            &neutral_entries[entry_index].ref,
            II42_SEGMENT_OBJECT_NEUTRAL_FOLD,
            bundle
        );
        if (status != II42_OK)
        {
            break;
        }
        for (uint32 group_index = entry_index;
             group_index < group_end && status == II42_OK;
             group_index++)
        {
            uint32 term_id = neutral_entries[group_index].term_id;
            uint32 first_run = run_index;
            bool minor = neutral_entries[group_index].minor;
            uint64 coverage = minor
                ? snapshot->term_fold_states[
                    term_id
                  ].neutral_minor_coverage
                : snapshot->term_fold_states[
                    term_id
                  ].neutral_coverage;
            ii42_term_fold_read_plan *plan =
                &snapshot->term_fold_plans[term_id];

            while (run_index < bundle->run_count &&
                   bundle->runs[run_index].term_id == term_id)
            {
                if (bundle->runs[run_index].coverage_sequence !=
                    coverage)
                {
                    status = II42_ERR_FORMAT;
                    break;
                }
                run_index++;
            }
            if (status != II42_OK || run_index == first_run)
            {
                status = II42_ERR_FORMAT;
                break;
            }
            if (minor)
            {
                plan->neutral_minor_coverage = coverage;
                plan->neutral_minor_bundle_index = bundle_index;
                plan->neutral_minor_first_run = first_run;
                plan->neutral_minor_run_count =
                    run_index - first_run;
            }
            else
            {
                plan->neutral_coverage = coverage;
                plan->neutral_bundle_index = bundle_index;
                plan->neutral_first_run = first_run;
                plan->neutral_run_count = run_index - first_run;
            }
        }
        if (status == II42_OK && run_index != bundle->run_count)
        {
            status = II42_ERR_FORMAT;
        }
        if (status != II42_OK)
        {
            break;
        }
        bundle_index++;
        entry_index = group_end;
    }
    free(neutral_entries);
    entry_index = 0;
    while (entry_index < impact_entry_count && status == II42_OK)
    {
        uint32 group_end = entry_index + 1;
        uint32 run_index = 0;
        bool eligible = true;
        ii42_term_fold_bundle bundle;

        while (group_end < impact_entry_count &&
               ii42_segment_object_refs_equal(
                    &impact_entries[entry_index].ref,
                    &impact_entries[group_end].ref
               ))
        {
            group_end++;
        }
        for (uint32 group_index = entry_index;
             group_index < group_end;
             group_index++)
        {
            if (!ii42_segment_impact_fold_state_eligible(
                    root,
                    &snapshot->manifest,
                    &snapshot->term_fold_states[
                        impact_entries[group_index].term_id
                    ]
                ))
            {
                eligible = false;
                break;
            }
        }
        ii42_term_fold_bundle_init(&bundle);
        status = ii42_segment_pages_read_fold_bundle(
            index_relation,
            root,
            &snapshot->manifest,
            &impact_entries[entry_index].ref,
            II42_SEGMENT_OBJECT_IMPACT_FOLD,
            &bundle
        );
        if (status != II42_OK)
        {
            ii42_term_fold_bundle_free(&bundle);
            break;
        }
        for (uint32 group_index = entry_index;
             group_index < group_end && status == II42_OK;
             group_index++)
        {
            uint32 term_id = impact_entries[group_index].term_id;
            const ii42_term_cow_fold_state *state =
                &snapshot->term_fold_states[term_id];

            if (run_index >= bundle.run_count ||
                bundle.runs[run_index].term_id != term_id ||
                bundle.runs[run_index].kind !=
                    II42_POSTING_EXTENT_LEXICAL_IMPACT ||
                bundle.runs[run_index].coverage_sequence !=
                    state->impact_coverage ||
                bundle.statistics_epoch !=
                    state->impact_statistics_epoch)
            {
                status = II42_ERR_FORMAT;
                break;
            }
            if (eligible)
            {
                ii42_term_fold_read_plan *plan =
                    &snapshot->term_fold_plans[term_id];

                plan->impact_coverage =
                    state->impact_coverage;
                plan->impact_statistics_epoch =
                    state->impact_statistics_epoch;
                plan->impact_bundle_index = bundle_index;
                plan->impact_first_run = run_index;
                plan->impact_run_count = 1;
            }
            run_index++;
        }
        if (status == II42_OK && run_index != bundle.run_count)
        {
            status = II42_ERR_FORMAT;
        }
        if (status == II42_OK && eligible)
        {
            snapshot->term_fold_bundles[bundle_index] = bundle;
            ii42_term_fold_bundle_init(&bundle);
            bundle_index++;
        }
        ii42_term_fold_bundle_free(&bundle);
        entry_index = group_end;
    }
    free(impact_entries);
    if (status == II42_OK && bundle_index != bundle_count)
    {
        status = II42_ERR_FORMAT;
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "term fold closure",
            status
        );
    }
}

void
ii42_segment_pages_load_sealed_snapshot(
    Relation index_relation,
    const ii42_segment_read_root *root,
    ii42_segment_storage_snapshot *snapshot_out
)
{
    ii42_segment_storage_snapshot *snapshot;
    const uint32 *doc_frequencies;
    ii42_status status;

    if (index_relation == NULL || root == NULL || snapshot_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 sealed snapshot load")));
    }
    status = ii42_segment_read_root_validate(root);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("read root", status);
    }

    snapshot = palloc0(sizeof(*snapshot));
    ii42_segment_storage_snapshot_init(snapshot);
    snapshot->root = *root;

    PG_TRY();
    {
        ii42_segment_pages_load_sealed_manifest_internal(
            index_relation,
            root,
            &snapshot->manifest,
            false
        );
        ii42_segment_pages_load_query_contract(
            index_relation,
            &snapshot->manifest,
            &snapshot->query_contract
        );
        ii42_segment_pages_load_document_block_extrema_all(
            index_relation,
            root,
            &snapshot->manifest,
            &snapshot->query_contract,
            &snapshot->document_block_extrema,
            &snapshot->document_block_count
        );
        ii42_segment_pages_load_term_accelerator(
            index_relation,
            root,
            &snapshot->manifest,
            &snapshot->term_directory,
            &snapshot->materialized_doc_frequencies,
            &snapshot->lexical_catalog_refs,
            &snapshot->term_fold_states
        );
        ii42_segment_pages_attach_query_vocabulary(
            index_relation,
            &snapshot->manifest,
            snapshot->lexical_catalog_refs,
            &snapshot->query_contract
        );
        free(snapshot->lexical_catalog_refs);
        snapshot->lexical_catalog_refs = NULL;
        doc_frequencies =
            snapshot->materialized_doc_frequencies != NULL
                ? snapshot->materialized_doc_frequencies
                : snapshot->manifest.doc_frequencies;
        ii42_segment_pages_validate_optional_object(
            index_relation,
            snapshot->manifest.flags,
            II42_SEGMENT_MANIFEST_FLAG_NEUTRAL_FOLD,
            &snapshot->manifest.neutral_fold
        );
        ii42_segment_pages_validate_optional_object(
            index_relation,
            snapshot->manifest.flags,
            II42_SEGMENT_MANIFEST_FLAG_IMPACT_FOLD,
            &snapshot->manifest.impact_fold
        );
        ii42_segment_pages_load_term_folds(
            index_relation,
            root,
            snapshot
        );
        ii42_segment_pages_load_payloads(index_relation, snapshot);
        ii42_segment_pages_validate_block_contract(snapshot);
        status = ii42_segment_index_metadata_build_base(
            &snapshot->query_contract,
            &snapshot->manifest,
            doc_frequencies,
            &snapshot->index_metadata
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "index metadata",
                status
            );
        }
        ii42_segment_pages_build_document_metadata(
            index_relation,
            root,
            snapshot
        );
        if (snapshot->term_fold_plans == NULL)
        {
            status = ii42_segment_read_view_build(
                &snapshot->index_metadata,
                &snapshot->manifest,
                &snapshot->term_directory,
                snapshot->payload_views,
                snapshot->manifest.segment_count,
                &snapshot->read_view
            );
        }
        else
        {
            status = ii42_segment_read_view_build_folded(
                &snapshot->index_metadata,
                &snapshot->manifest,
                &snapshot->term_directory,
                snapshot->payload_views,
                snapshot->manifest.segment_count,
                snapshot->term_fold_bundles,
                snapshot->term_fold_bundle_count,
                snapshot->term_fold_plans,
                snapshot->manifest.vocab_size,
                &snapshot->read_view
            );
        }
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "sealed read view",
                status
            );
        }
        snapshot->corpus_stats.document_count =
            snapshot->manifest.visible_document_count;
        snapshot->corpus_stats.total_document_length =
            snapshot->manifest.total_document_length;
        snapshot->corpus_stats.doc_frequencies =
            doc_frequencies;
        snapshot->corpus_stats.vocab_size =
            snapshot->manifest.vocab_size;
        ii42_segment_pages_load_l0_snapshot(
            index_relation,
            root,
            &snapshot->l0_snapshot
        );

        ii42_segment_storage_snapshot_free(snapshot_out);
        *snapshot_out = *snapshot;
        pfree(snapshot);
    }
    PG_CATCH();
    {
        ii42_segment_storage_snapshot_free(snapshot);
        pfree(snapshot);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

typedef struct ii42_segment_bundle_write_cleanup
{
    uint8 *serialized_bytes;
    ii42_segment_payload_view *payload_views;
    ii42_term_directory term_directory;
    ii42_term_cow_tree term_cow_tree;
    ii42_document_cow_tree document_cow_tree;
    ii42_lexicon_cow_tree lexicon_cow_tree;
} ii42_segment_bundle_write_cleanup;

static bool
ii42_segment_object_ref_is_zero(
    const ii42_segment_object_ref *ref
)
{
    static const ii42_segment_object_ref zero_ref = {0};

    return memcmp(ref, &zero_ref, sizeof(*ref)) == 0;
}

static bool
ii42_segment_object_refs_equal(
    const ii42_segment_object_ref *left,
    const ii42_segment_object_ref *right
)
{
    return left != NULL &&
        right != NULL &&
        left->object_kind == right->object_kind &&
        left->start_block == right->start_block &&
        left->page_count == right->page_count &&
        left->object_id == right->object_id &&
        left->owner_manifest_id == right->owner_manifest_id &&
        left->object_bytes == right->object_bytes &&
        left->object_checksum == right->object_checksum;
}

static void
ii42_segment_bundle_write_cleanup_free(
    ii42_segment_bundle_write_cleanup *cleanup
)
{
    if (cleanup == NULL)
    {
        return;
    }
    free(cleanup->serialized_bytes);
    if (cleanup->payload_views != NULL)
    {
        pfree(cleanup->payload_views);
    }
    ii42_term_directory_free(&cleanup->term_directory);
    ii42_term_cow_tree_free(&cleanup->term_cow_tree);
    ii42_document_cow_tree_free(&cleanup->document_cow_tree);
    ii42_lexicon_cow_tree_free(&cleanup->lexicon_cow_tree);
    pfree(cleanup);
}

static void
ii42_segment_pages_require_unpublished_manifest(
    const ii42_segment_manifest *manifest,
    const ii42_segment_payload *payloads,
    size_t payload_count
)
{
    uint32 segment_index;

    if (manifest == NULL || manifest->manifest_id == 0 ||
        manifest->statistics_epoch == 0 ||
        manifest->segment_count > II42_SEGMENT_MANIFEST_MAX_SEGMENTS ||
        (manifest->segment_count > 0 && manifest->segments == NULL) ||
        (manifest->vocab_size > 0 &&
         manifest->doc_frequencies == NULL) ||
        manifest->visible_document_count >
            manifest->document_slot_count ||
        manifest->document_slot_count > UINT32_MAX ||
        payload_count != manifest->segment_count ||
        (payload_count > 0 && payloads == NULL) ||
        !ii42_segment_object_ref_is_zero(&manifest->query_contract) ||
        !ii42_segment_object_ref_is_zero(&manifest->term_directory) ||
        !ii42_segment_object_ref_is_zero(&manifest->neutral_fold) ||
        !ii42_segment_object_ref_is_zero(&manifest->impact_fold) ||
        !ii42_segment_object_ref_is_zero(
            &manifest->document_directory) ||
        !ii42_segment_object_ref_is_zero(
            &manifest->lexicon_lookup) ||
        manifest->lexicon_hash_seed != 0 ||
        (manifest->flags &
         (II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY |
          II42_SEGMENT_MANIFEST_FLAG_NEUTRAL_FOLD |
          II42_SEGMENT_MANIFEST_FLAG_IMPACT_FOLD |
          II42_SEGMENT_MANIFEST_FLAG_DOCUMENT_DIRECTORY |
          II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP)) != 0)
    {
        ereport(
            ERROR,
            (errmsg("ii42 segment manifest is already published"))
        );
    }
    for (segment_index = 0;
         segment_index < manifest->segment_count;
         segment_index++)
    {
        const ii42_segment_descriptor *descriptor =
            &manifest->segments[segment_index];

        if (descriptor->start_block != 0 ||
            descriptor->block_count != 0 ||
            descriptor->payload_bytes != 0 ||
            descriptor->payload_checksum != 0 ||
            descriptor->payload_owner_manifest_id != 0)
        {
            ereport(
                ERROR,
                (errmsg(
                    "ii42 segment descriptor is already published"
                ))
            );
        }
    }
}

static void
ii42_segment_pages_write_query_contract(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    const ii42_segment_query_contract *query_contract,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    size_t size = 0;
    ii42_status status;

    status = ii42_segment_query_contract_serialize(
        query_contract,
        manifest,
        &cleanup->serialized_bytes,
        &size
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "query contract",
            status
        );
    }
    ii42_segment_pages_write_internal(
        index_relation,
        II42_SEGMENT_OBJECT_QUERY_CONTRACT,
        manifest->manifest_id,
        manifest->manifest_id,
        cleanup->serialized_bytes,
        size,
        reuse_arena,
        &manifest->query_contract
    );
    free(cleanup->serialized_bytes);
    cleanup->serialized_bytes = NULL;
}

static void
ii42_segment_pages_write_lexical_catalog(
    Relation index_relation,
    uint64 owner_manifest_id,
    uint32 first_term_id,
    uint32 term_count,
    const char *const *terms,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_object_ref *ref_out
)
{
    ii42_lexical_catalog catalog;
    size_t size = 0;
    ii42_status status;

    if (term_count == 0 || terms == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 lexical catalog write")));
    }
    ii42_lexical_catalog_init(&catalog);
    status = ii42_lexical_catalog_build(
        owner_manifest_id,
        first_term_id,
        term_count,
        terms,
        &catalog
    );
    if (status == II42_OK)
    {
        status = ii42_lexical_catalog_serialize(
            &catalog,
            &cleanup->serialized_bytes,
            &size
        );
    }
    ii42_lexical_catalog_free(&catalog);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "lexical catalog",
            status
        );
    }
    ii42_segment_pages_write_internal(
        index_relation,
        II42_SEGMENT_OBJECT_LEXICAL_CATALOG,
        owner_manifest_id,
        owner_manifest_id,
        cleanup->serialized_bytes,
        size,
        reuse_arena,
        ref_out
    );
    free(cleanup->serialized_bytes);
    cleanup->serialized_bytes = NULL;
}

static void
ii42_segment_pages_write_payload(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    ii42_segment_descriptor *descriptor,
    const ii42_segment_payload *payload,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    ii42_segment_object_ref ref;
    size_t size = 0;
    uint64 checksum = 0;
    ii42_status status;

    status = ii42_segment_payload_serialize(
        payload,
        manifest,
        descriptor,
        &cleanup->serialized_bytes,
        &size,
        &checksum
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "segment payload",
            status
        );
    }
    ii42_segment_pages_write_internal(
        index_relation,
        II42_SEGMENT_OBJECT_PAYLOAD,
        descriptor->segment_id,
        manifest->manifest_id,
        cleanup->serialized_bytes,
        size,
        reuse_arena,
        &ref
    );
    if (ref.object_bytes != size ||
        ref.object_checksum != checksum)
    {
        ereport(
            ERROR,
            (errmsg("ii42 segment payload identity mismatch"))
        );
    }
    descriptor->start_block = ref.start_block;
    descriptor->block_count = ref.page_count;
    descriptor->payload_bytes = ref.object_bytes;
    descriptor->payload_checksum = ref.object_checksum;
    descriptor->size_class =
        ii42_segment_size_class(ref.object_bytes);
    descriptor->payload_owner_manifest_id =
        ref.owner_manifest_id;
    free(cleanup->serialized_bytes);
    cleanup->serialized_bytes = NULL;
}

static void
ii42_segment_pages_write_payloads(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    const ii42_segment_payload *payloads,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    uint32 segment_index;

    if (manifest->segment_count > 0)
    {
        cleanup->payload_views = palloc0(
            (Size) manifest->segment_count *
            sizeof(*cleanup->payload_views)
        );
    }
    for (segment_index = 0;
         segment_index < manifest->segment_count;
         segment_index++)
    {
        ii42_segment_descriptor *descriptor =
            &manifest->segments[segment_index];

        ii42_segment_pages_write_payload(
            index_relation,
            manifest,
            descriptor,
            &payloads[segment_index],
            cleanup,
            reuse_arena
        );
        ii42_segment_payload_as_view(
            &payloads[segment_index],
            &cleanup->payload_views[segment_index]
        );
    }
}

static ii42_status
ii42_segment_pages_build_document_cow(
    const ii42_segment_manifest *manifest,
    const ii42_segment_payload *payloads,
    size_t payload_count,
    ii42_document_cow_tree *tree
)
{
    ii42_document_cow_record *records = NULL;
    ii42_status status = II42_OK;

    if (manifest == NULL || tree == NULL ||
        payload_count != manifest->segment_count ||
        (payload_count > 0 && payloads == NULL))
    {
        return II42_ERR_INVALID;
    }
    if (manifest->document_slot_count == 0)
    {
        return II42_OK;
    }
    if (manifest->document_slot_count >
        SIZE_MAX / sizeof(*records))
    {
        return II42_ERR_RANGE;
    }
    records = calloc(
        (size_t) manifest->document_slot_count,
        sizeof(*records)
    );
    if (records == NULL)
    {
        return II42_ERR_NOMEM;
    }

    for (size_t payload_index = 0;
         status == II42_OK && payload_index < payload_count;
         payload_index++)
    {
        const ii42_segment_payload *payload =
            &payloads[payload_index];

        for (uint32 version_index = 0;
             version_index < payload->version_count;
             version_index++)
        {
            const ii42_document_version_record *version =
                &payload->versions[version_index];

            if (version->document_slot >=
                    manifest->document_slot_count ||
                records[version->document_slot]
                    .version.born_sequence != 0)
            {
                status = II42_ERR_FORMAT;
                break;
            }
            records[version->document_slot].version = *version;
        }
        for (uint32 retirement_index = 0;
             status == II42_OK &&
             retirement_index < payload->retirement_count;
             retirement_index++)
        {
            const ii42_document_retirement_record *retirement =
                &payload->retirements[retirement_index];

            if (retirement->document_slot >=
                    manifest->document_slot_count ||
                records[retirement->document_slot]
                    .retirement.retirement_sequence != 0)
            {
                status = II42_ERR_FORMAT;
                break;
            }
            records[retirement->document_slot].retirement =
                *retirement;
        }
        for (uint32 semantic_index = 0;
             status == II42_OK &&
             semantic_index < payload->semantic_state_count;
             semantic_index++)
        {
            const ii42_semantic_state_record *semantic =
                &payload->semantic_states[semantic_index];

            if (semantic->document_slot >=
                    manifest->document_slot_count ||
                records[semantic->document_slot]
                    .semantic_state.transition_sequence != 0)
            {
                status = II42_ERR_FORMAT;
                break;
            }
            records[semantic->document_slot].semantic_state =
                *semantic;
        }
    }
    for (uint64 document_slot = 0;
         status == II42_OK &&
         document_slot < manifest->document_slot_count;
         document_slot++)
    {
        if (records[document_slot].version.born_sequence == 0)
        {
            status = II42_ERR_FORMAT;
        }
    }
    if (status == II42_OK)
    {
        status = ii42_document_cow_tree_build(
            records,
            manifest->document_slot_count,
            manifest->manifest_id,
            tree
        );
    }
    free(records);
    return status;
}

static int
ii42_segment_pages_compare_document_slots(
    const void *left,
    const void *right
)
{
    uint64 left_slot = *(const uint64 *) left;
    uint64 right_slot = *(const uint64 *) right;

    if (left_slot < right_slot)
    {
        return -1;
    }
    if (left_slot > right_slot)
    {
        return 1;
    }
    return 0;
}

static size_t
ii42_segment_pages_find_document_update(
    const ii42_document_cow_record *updates,
    size_t update_count,
    uint64 document_slot
)
{
    size_t low = 0;
    size_t high = update_count;

    while (low < high)
    {
        size_t middle = low + (high - low) / 2;
        uint64 middle_slot =
            updates[middle].version.document_slot;

        if (middle_slot < document_slot)
        {
            low = middle + 1;
        }
        else
        {
            high = middle;
        }
    }
    return low < update_count &&
        updates[low].version.document_slot == document_slot
        ? low
        : SIZE_MAX;
}

static ii42_status
ii42_segment_pages_build_document_updates(
    const ii42_segment_payload *payload,
    uint64 old_document_slot_count,
    uint64 next_document_slot_count,
    ii42_document_cow_object_loader loader,
    void *loader_context,
    const ii42_document_cow_ref *old_root,
    ii42_document_cow_record **updates_out,
    size_t *update_count_out
)
{
    ii42_document_cow_record *updates = NULL;
    uint64 *slots = NULL;
    uint8 *version_seen = NULL;
    uint8 *retirement_seen = NULL;
    uint8 *semantic_seen = NULL;
    size_t source_count;
    size_t slot_count = 0;
    size_t update_count = 0;
    ii42_status status = II42_OK;

    if (payload == NULL || updates_out == NULL ||
        update_count_out == NULL ||
        next_document_slot_count < old_document_slot_count ||
        (old_document_slot_count > 0 &&
         (loader == NULL || old_root == NULL)))
    {
        return II42_ERR_INVALID;
    }
    *updates_out = NULL;
    *update_count_out = 0;
    if ((size_t) payload->version_count >
            SIZE_MAX - payload->retirement_count ||
        (size_t) payload->version_count +
            payload->retirement_count >
            SIZE_MAX - payload->semantic_state_count)
    {
        return II42_ERR_RANGE;
    }
    source_count = (size_t) payload->version_count +
        payload->retirement_count +
        payload->semantic_state_count;
    if (source_count == 0 ||
        source_count > SIZE_MAX / sizeof(*slots))
    {
        return II42_ERR_FORMAT;
    }
    slots = malloc(source_count * sizeof(*slots));
    if (slots == NULL)
    {
        return II42_ERR_NOMEM;
    }
    for (uint32 index = 0; index < payload->version_count; index++)
    {
        slots[slot_count++] =
            payload->versions[index].document_slot;
    }
    for (uint32 index = 0;
         index < payload->retirement_count;
         index++)
    {
        slots[slot_count++] =
            payload->retirements[index].document_slot;
    }
    for (uint32 index = 0;
         index < payload->semantic_state_count;
         index++)
    {
        slots[slot_count++] =
            payload->semantic_states[index].document_slot;
    }
    qsort(
        slots,
        slot_count,
        sizeof(*slots),
        ii42_segment_pages_compare_document_slots
    );
    for (size_t index = 0; index < slot_count; index++)
    {
        if (slots[index] >= next_document_slot_count)
        {
            status = II42_ERR_FORMAT;
            goto done;
        }
        if (index == 0 || slots[index - 1] != slots[index])
        {
            slots[update_count++] = slots[index];
        }
    }

    updates = calloc(update_count, sizeof(*updates));
    version_seen = calloc(update_count, sizeof(*version_seen));
    retirement_seen = calloc(
        update_count,
        sizeof(*retirement_seen)
    );
    semantic_seen = calloc(update_count, sizeof(*semantic_seen));
    if (updates == NULL || version_seen == NULL ||
        retirement_seen == NULL || semantic_seen == NULL)
    {
        status = II42_ERR_NOMEM;
        goto done;
    }
    for (size_t index = 0; index < update_count; index++)
    {
        uint64 document_slot = slots[index];

        if (document_slot < old_document_slot_count)
        {
            status = ii42_document_cow_lookup_external(
                old_root,
                old_document_slot_count,
                document_slot,
                loader,
                loader_context,
                &updates[index]
            );
            if (status != II42_OK)
            {
                goto done;
            }
        }
        else
        {
            updates[index].version.document_slot =
                document_slot;
        }
    }

    for (uint32 index = 0; index < payload->version_count; index++)
    {
        const ii42_document_version_record *version =
            &payload->versions[index];
        size_t update_index =
            ii42_segment_pages_find_document_update(
                updates,
                update_count,
                version->document_slot
            );

        if (update_index == SIZE_MAX ||
            version_seen[update_index] != 0)
        {
            status = II42_ERR_FORMAT;
            goto done;
        }
        updates[update_index].version = *version;
        version_seen[update_index] = 1;
    }
    for (uint32 index = 0;
         index < payload->retirement_count;
         index++)
    {
        const ii42_document_retirement_record *retirement =
            &payload->retirements[index];
        size_t update_index =
            ii42_segment_pages_find_document_update(
                updates,
                update_count,
                retirement->document_slot
            );

        if (update_index == SIZE_MAX ||
            retirement_seen[update_index] != 0)
        {
            status = II42_ERR_FORMAT;
            goto done;
        }
        updates[update_index].retirement = *retirement;
        retirement_seen[update_index] = 1;
    }
    for (uint32 index = 0;
         index < payload->semantic_state_count;
         index++)
    {
        const ii42_semantic_state_record *semantic =
            &payload->semantic_states[index];
        size_t update_index =
            ii42_segment_pages_find_document_update(
                updates,
                update_count,
                semantic->document_slot
            );

        if (update_index == SIZE_MAX ||
            semantic_seen[update_index] != 0)
        {
            status = II42_ERR_FORMAT;
            goto done;
        }
        updates[update_index].semantic_state = *semantic;
        semantic_seen[update_index] = 1;
    }
    for (size_t index = 0; index < update_count; index++)
    {
        if (slots[index] >= old_document_slot_count &&
            version_seen[index] == 0)
        {
            status = II42_ERR_FORMAT;
            goto done;
        }
    }

done:
    free(semantic_seen);
    free(retirement_seen);
    free(version_seen);
    free(slots);
    if (status != II42_OK)
    {
        free(updates);
        return status;
    }
    *updates_out = updates;
    *update_count_out = update_count;
    return II42_OK;
}

static void
ii42_segment_pages_write_document_directory(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    const ii42_segment_payload *payloads,
    size_t payload_count,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    ii42_status status;

    if (manifest->document_slot_count == 0)
    {
        return;
    }
    status = ii42_segment_pages_build_document_cow(
        manifest,
        payloads,
        payload_count,
        &cleanup->document_cow_tree
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW document-directory build",
            status
        );
    }
    ii42_segment_pages_write_document_cow_objects_internal(
        index_relation,
        &cleanup->document_cow_tree,
        manifest->manifest_id,
        reuse_arena,
        &manifest->document_directory
    );
    manifest->flags |=
        II42_SEGMENT_MANIFEST_FLAG_DOCUMENT_DIRECTORY;
}

static void
ii42_segment_pages_write_cow_term_directory(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    const ii42_segment_object_ref *lexical_catalog,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    ii42_status status;

    status = ii42_term_directory_build_from_payloads(
        manifest,
        cleanup->payload_views,
        manifest->segment_count,
        &cleanup->term_directory
    );
    if (status == II42_OK)
    {
        status = ii42_term_cow_tree_build(
            &cleanup->term_directory,
            manifest,
            lexical_catalog,
            &cleanup->term_cow_tree
        );
    }
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW term-directory build",
            status
        );
    }
    ii42_segment_pages_write_term_cow_objects_internal(
        index_relation,
        &cleanup->term_cow_tree,
        1,
        manifest->manifest_id,
        reuse_arena,
        &manifest->term_directory
    );
    manifest->flags &=
        ~II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY;
    manifest->flags |=
        II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY;
    free(manifest->doc_frequencies);
    manifest->doc_frequencies = NULL;
}

static uint64
ii42_segment_pages_initial_lexicon_hash_seed(
    Relation index_relation,
    const ii42_segment_manifest *manifest
)
{
    uint64 seed;

    seed = ((uint64) RelationGetRelid(index_relation) << 32) ^
        manifest->manifest_id ^ UINT64_C(0x9E3779B97F4A7C15);
    seed = ii42_lexicon_cow_hash(
        manifest->contract_hash,
        sizeof(manifest->contract_hash),
        seed
    );
    return seed == 0 ? UINT64_C(0xA0761D6478BD642F) : seed;
}

static void
ii42_segment_pages_write_lexicon_lookup(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    const ii42_segment_query_contract *query_contract,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    ii42_lexicon_cow_key *keys;
    ii42_status status;

    if ((query_contract->flags &
         II42_QUERY_CONTRACT_FLAG_VOCABULARY) == 0 ||
        manifest->vocab_size == 0)
    {
        return;
    }
    keys = palloc0(sizeof(*keys) * (Size) manifest->vocab_size);
    for (uint32 term_id = 0;
         term_id < manifest->vocab_size;
         term_id++)
    {
        size_t bytes_len = strlen(query_contract->vocab[term_id]);

        if (bytes_len == 0 || bytes_len > UINT32_MAX)
        {
            ereport(ERROR, (errmsg("invalid ii42 lexical lookup term")));
        }
        keys[term_id].bytes =
            (const uint8 *) query_contract->vocab[term_id];
        keys[term_id].bytes_len = (uint32) bytes_len;
        keys[term_id].term_id = term_id;
    }
    manifest->lexicon_hash_seed =
        ii42_segment_pages_initial_lexicon_hash_seed(
            index_relation,
            manifest
        );
    status = ii42_lexicon_cow_tree_build(
        keys,
        manifest->vocab_size,
        manifest->lexicon_hash_seed,
        manifest->manifest_id,
        &cleanup->lexicon_cow_tree
    );
    pfree(keys);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW lexical-lookup build",
            status
        );
    }
    ii42_segment_pages_write_lexicon_cow_objects_internal(
        index_relation,
        &cleanup->lexicon_cow_tree,
        manifest->manifest_id,
        reuse_arena,
        &manifest->lexicon_lookup
    );
    manifest->flags |= II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP;
}

static void
ii42_segment_pages_write_manifest(
    Relation index_relation,
    const ii42_segment_manifest *manifest,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_object_ref *manifest_ref_out
)
{
    size_t size = 0;
    ii42_status status;

    status = ii42_segment_manifest_serialize(
        manifest,
        &cleanup->serialized_bytes,
        &size
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("manifest", status);
    }
    ii42_segment_pages_write_internal(
        index_relation,
        II42_SEGMENT_OBJECT_MANIFEST,
        manifest->manifest_id,
        manifest->manifest_id,
        cleanup->serialized_bytes,
        size,
        reuse_arena,
        manifest_ref_out
    );
    free(cleanup->serialized_bytes);
    cleanup->serialized_bytes = NULL;
}

void
ii42_segment_pages_write_sealed_bundle(
    Relation index_relation,
    ii42_segment_manifest *manifest,
    const ii42_segment_query_contract *query_contract,
    const ii42_segment_payload *payloads,
    size_t payload_count,
    uint64 active_l0_segment_id,
    uint64 next_sequence,
    ii42_segment_read_root *root_out
)
{
    ii42_segment_bundle_write_cleanup *cleanup;
    ii42_segment_read_root root;
    ii42_segment_object_ref lexical_catalog = {0};
    uint64 max_segment_id;
    uint32 segment_index;
    ii42_status status;

    if (index_relation == NULL || manifest == NULL ||
        query_contract == NULL || root_out == NULL ||
        active_l0_segment_id == 0 ||
        active_l0_segment_id == manifest->manifest_id ||
        next_sequence <= manifest->max_sequence)
    {
        ereport(ERROR, (errmsg("invalid ii42 sealed bundle write")));
    }
    ii42_segment_pages_require_unpublished_manifest(
        manifest,
        payloads,
        payload_count
    );
    max_segment_id = Max(active_l0_segment_id, manifest->manifest_id);
    for (segment_index = 0;
         segment_index < manifest->segment_count;
         segment_index++)
    {
        if (manifest->segments[segment_index].segment_id ==
            active_l0_segment_id)
        {
            ereport(
                ERROR,
                (errmsg("ii42 active L0 identity is not unique"))
            );
        }
        if (manifest->segments[segment_index].segment_id > max_segment_id)
        {
            max_segment_id =
                manifest->segments[segment_index].segment_id;
        }
    }
    if (max_segment_id == UINT64_MAX)
    {
        ereport(ERROR, (errmsg("ii42 segment identity is exhausted")));
    }
    status = ii42_segment_query_contract_validate(
        query_contract,
        manifest
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "query contract",
            status
        );
    }

    cleanup = palloc0(sizeof(*cleanup));
    ii42_term_directory_init(&cleanup->term_directory);
    ii42_term_cow_tree_init(&cleanup->term_cow_tree);
    ii42_document_cow_tree_init(&cleanup->document_cow_tree);
    ii42_lexicon_cow_tree_init(&cleanup->lexicon_cow_tree);
    memset(&root, 0, sizeof(root));

    PG_TRY();
    {
        ii42_segment_pages_write_query_contract(
            index_relation,
            manifest,
            query_contract,
            cleanup,
            NULL
        );
        if ((query_contract->flags &
             II42_QUERY_CONTRACT_FLAG_VOCABULARY) != 0)
        {
            ii42_segment_pages_write_lexical_catalog(
                index_relation,
                manifest->manifest_id,
                0,
                manifest->vocab_size,
                (const char *const *) query_contract->vocab,
                cleanup,
                NULL,
                &lexical_catalog
            );
        }
        ii42_segment_pages_write_lexicon_lookup(
            index_relation,
            manifest,
            query_contract,
            cleanup,
            NULL
        );
        ii42_segment_pages_write_payloads(
            index_relation,
            manifest,
            payloads,
            cleanup,
            NULL
        );
        ii42_segment_pages_write_document_directory(
            index_relation,
            manifest,
            payloads,
            payload_count,
            cleanup,
            NULL
        );
        ii42_segment_pages_write_cow_term_directory(
            index_relation,
            manifest,
            ii42_segment_object_ref_is_zero(&lexical_catalog)
                ? NULL
                : &lexical_catalog,
            cleanup,
            NULL
        );
        ii42_segment_pages_write_manifest(
            index_relation,
            manifest,
            cleanup,
            NULL,
            &root.manifest
        );
        root.root_id = manifest->manifest_id;
        root.next_sequence = next_sequence;
        root.next_document_slot = manifest->document_slot_count;
        root.next_segment_id = max_segment_id + 1;
        root.active_l0.segment_id = active_l0_segment_id;
        root.published_block_high_watermark =
            RelationGetNumberOfBlocks(index_relation);
        status = ii42_segment_manifest_validate_published(
            manifest,
            &root.manifest,
            root.published_block_high_watermark
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "published manifest closure",
                status
            );
        }
        status = ii42_segment_read_root_validate(&root);
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error("read root", status);
        }
        *root_out = root;
        ii42_segment_bundle_write_cleanup_free(cleanup);
    }
    PG_CATCH();
    {
        ii42_segment_bundle_write_cleanup_free(cleanup);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_require_cow_append(
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    const ii42_segment_manifest *next_manifest,
    const char *const *lexical_terms,
    uint32 lexical_term_count,
    const ii42_segment_payload *new_payload,
    const ii42_l0_storage_snapshot *retired_l0
)
{
    const ii42_segment_descriptor *new_descriptor;
    ii42_status status;
    uint32 segment_index;

    if (build_root == NULL || old_manifest == NULL ||
        next_manifest == NULL || new_payload == NULL ||
        retired_l0 == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW segment append")));
    }
    status = ii42_segment_read_root_validate(build_root);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("read root", status);
    }
    status = ii42_segment_manifest_validate_published(
        old_manifest,
        &build_root->manifest,
        build_root->published_block_high_watermark
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW ancestor manifest",
            status
        );
    }
    if (build_root->root_id != old_manifest->manifest_id ||
        build_root->pending_l0.segment_id == 0 ||
        old_manifest->segment_count >=
            II42_SEGMENT_MANIFEST_MAX_SEGMENTS ||
        next_manifest->manifest_id != build_root->next_segment_id ||
        next_manifest->parent_manifest_id != old_manifest->manifest_id ||
        next_manifest->segment_count !=
            old_manifest->segment_count + 1 ||
        next_manifest->segments == NULL ||
        next_manifest->max_sequence !=
            build_root->pending_l0.max_sequence ||
        next_manifest->statistics_epoch <=
            old_manifest->statistics_epoch ||
        next_manifest->document_slot_count <
            old_manifest->document_slot_count ||
        next_manifest->document_slot_count >
            build_root->next_document_slot ||
        next_manifest->vocab_size < old_manifest->vocab_size ||
        memcmp(
            next_manifest->contract_hash,
            old_manifest->contract_hash,
            II42_SEGMENT_CONTRACT_HASH_BYTES
        ) != 0 ||
        next_manifest->flags !=
            (old_manifest->flags &
             (II42_SEGMENT_MANIFEST_FLAG_SAE |
              II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP)) ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->term_directory) ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->neutral_fold) ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->impact_fold) ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->document_directory) ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->lexicon_lookup) ||
        next_manifest->lexicon_hash_seed !=
            old_manifest->lexicon_hash_seed ||
        next_manifest->neutral_fold_coverage != 0 ||
        next_manifest->impact_fold_coverage != 0 ||
        next_manifest->impact_statistics_epoch != 0 ||
        next_manifest->doc_frequencies != NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW manifest transition")));
    }
    if (retired_l0->record_count !=
            build_root->pending_l0.record_count ||
        retired_l0->page_count != build_root->pending_l0.page_count ||
        retired_l0->payload_bytes !=
            build_root->pending_l0.payload_bytes ||
        retired_l0->page_blocks == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 retired pending L0")));
    }
    for (segment_index = 0;
         segment_index < old_manifest->segment_count;
         segment_index++)
    {
        if (!ii42_segment_descriptor_equal(
                &old_manifest->segments[segment_index],
                &next_manifest->segments[segment_index]))
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW descriptor prefix changed"))
            );
        }
    }

    new_descriptor =
        &next_manifest->segments[old_manifest->segment_count];
    if (new_descriptor->segment_id !=
            build_root->pending_l0.segment_id ||
        new_descriptor->min_sequence !=
            build_root->pending_l0.min_sequence ||
        new_descriptor->max_sequence !=
            build_root->pending_l0.max_sequence ||
        new_descriptor->start_block != 0 ||
        new_descriptor->block_count != 0 ||
        new_descriptor->payload_bytes != 0 ||
        new_descriptor->payload_checksum != 0 ||
        new_descriptor->payload_owner_manifest_id != 0)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW tail descriptor")));
    }
    if (!ii42_segment_object_refs_equal(
            &next_manifest->query_contract,
            &old_manifest->query_contract))
    {
        ereport(ERROR, (errmsg("invalid ii42 reused query contract")));
    }
    if ((lexical_term_count == 0) != (lexical_terms == NULL))
    {
        ereport(ERROR, (errmsg("invalid ii42 lexical catalog suffix")));
    }
    if ((old_manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP) != 0 &&
        lexical_term_count == 0 &&
        next_manifest->vocab_size != old_manifest->vocab_size)
    {
        ereport(ERROR, (errmsg("missing ii42 lexical lookup suffix")));
    }
    if (lexical_term_count > 0)
    {
        if (((old_manifest->flags &
              II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP) == 0 &&
             old_manifest->vocab_size != 0) ||
            next_manifest->vocab_size <= old_manifest->vocab_size ||
            lexical_term_count !=
                next_manifest->vocab_size - old_manifest->vocab_size)
        {
            ereport(
                ERROR,
                (errmsg("invalid ii42 lexical catalog source"))
            );
        }
        for (uint32 term_index = 0;
             term_index < lexical_term_count;
             term_index++)
        {
            if (lexical_terms[term_index] == NULL)
            {
                ereport(
                    ERROR,
                    (errmsg("invalid ii42 lexical catalog term"))
                );
            }
        }
    }
    status = ii42_segment_payload_validate(
        new_payload,
        next_manifest,
        new_descriptor
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW segment payload",
            status
        );
    }
}

static void
ii42_segment_pages_write_cow_lexicon_append(
    Relation index_relation,
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    ii42_segment_manifest *next_manifest,
    const char *const *lexical_terms,
    uint32 lexical_term_count,
    ii42_segment_bundle_write_cleanup *cleanup,
    ii42_segment_page_reuse_arena *reuse_arena
)
{
    ii42_lexicon_cow_page_loader_context loader;
    ii42_lexicon_cow_update_stats update_stats;
    ii42_lexicon_cow_key *keys = NULL;
    bool old_has_lookup;
    ii42_status status;

    old_has_lookup =
        (old_manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP) != 0;
    if (lexical_term_count == 0)
    {
        if (old_has_lookup)
        {
            next_manifest->lexicon_lookup =
                old_manifest->lexicon_lookup;
            next_manifest->lexicon_hash_seed =
                old_manifest->lexicon_hash_seed;
            next_manifest->flags |=
                II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP;
        }
        return;
    }

    keys = palloc0(sizeof(*keys) * (Size) lexical_term_count);
    for (uint32 term_index = 0;
         term_index < lexical_term_count;
         term_index++)
    {
        size_t bytes_len = strlen(lexical_terms[term_index]);

        if (bytes_len == 0 || bytes_len > UINT32_MAX)
        {
            ereport(ERROR, (errmsg("invalid ii42 lexical lookup term")));
        }
        keys[term_index].bytes =
            (const uint8 *) lexical_terms[term_index];
        keys[term_index].bytes_len = (uint32) bytes_len;
        keys[term_index].term_id =
            old_manifest->vocab_size + term_index;
    }
    memset(&loader, 0, sizeof(loader));
    memset(&update_stats, 0, sizeof(update_stats));
    if (old_has_lookup)
    {
        status = ii42_segment_pages_open_lexicon_cow(
            index_relation,
            &old_manifest->lexicon_lookup,
            build_root->published_block_high_watermark,
            old_manifest->manifest_id,
            &loader
        );
        if (status == II42_OK)
        {
            status = ii42_lexicon_cow_build_external_append_patch(
                &loader.root_object.ref,
                old_manifest->lexicon_hash_seed,
                old_manifest->vocab_size,
                keys,
                lexical_term_count,
                next_manifest->manifest_id,
                ii42_segment_pages_load_lexicon_cow_object,
                &loader,
                &cleanup->lexicon_cow_tree,
                &update_stats
            );
        }
    }
    else
    {
        next_manifest->lexicon_hash_seed =
            ii42_segment_pages_initial_lexicon_hash_seed(
                index_relation,
                next_manifest
            );
        status = ii42_lexicon_cow_tree_build(
            keys,
            lexical_term_count,
            next_manifest->lexicon_hash_seed,
            next_manifest->manifest_id,
            &cleanup->lexicon_cow_tree
        );
    }
    pfree(keys);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW lexical-lookup append patch",
            status
        );
    }
    ii42_segment_pages_write_lexicon_cow_objects_internal(
        index_relation,
        &cleanup->lexicon_cow_tree,
        next_manifest->manifest_id,
        reuse_arena,
        &next_manifest->lexicon_lookup
    );
    next_manifest->flags |=
        II42_SEGMENT_MANIFEST_FLAG_LEXICON_LOOKUP;
}

void
ii42_segment_pages_write_cow_append(
    Relation index_relation,
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    ii42_segment_manifest *next_manifest,
    const char *const *lexical_terms,
    uint32 lexical_term_count,
    const ii42_segment_payload *new_payload,
    const ii42_l0_storage_snapshot *retired_l0,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_cow_result *result_out
)
{
    ii42_segment_bundle_write_cleanup *cleanup;
    ii42_term_cow_page_loader_context loader;
    ii42_term_cow_update_stats update_stats;
    ii42_document_cow_page_loader_context document_loader;
    ii42_document_cow_update_stats document_update_stats;
    ii42_document_cow_record *document_updates = NULL;
    size_t document_update_count = 0;
    ii42_segment_cow_result result;
    ii42_segment_payload_view payload_view;
    ii42_segment_descriptor *new_descriptor;
    ii42_segment_object_ref lexical_catalog = {0};
    bool has_document_updates;
    ii42_status status;

    if (index_relation == NULL || result_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW segment write")));
    }
    ii42_segment_pages_require_cow_append(
        build_root,
        old_manifest,
        next_manifest,
        lexical_terms,
        lexical_term_count,
        new_payload,
        retired_l0
    );
    cleanup = palloc0(sizeof(*cleanup));
    ii42_term_directory_init(&cleanup->term_directory);
    ii42_term_cow_tree_init(&cleanup->term_cow_tree);
    ii42_document_cow_tree_init(&cleanup->document_cow_tree);
    ii42_lexicon_cow_tree_init(&cleanup->lexicon_cow_tree);
    memset(&loader, 0, sizeof(loader));
    memset(&update_stats, 0, sizeof(update_stats));
    memset(&document_loader, 0, sizeof(document_loader));
    memset(&document_update_stats, 0, sizeof(document_update_stats));
    memset(&result, 0, sizeof(result));
    new_descriptor =
        &next_manifest->segments[old_manifest->segment_count];
    ii42_segment_payload_as_view(new_payload, &payload_view);
    has_document_updates =
        new_payload->version_count > 0 ||
        new_payload->retirement_count > 0 ||
        new_payload->semantic_state_count > 0;

    PG_TRY();
    {
        if (lexical_term_count > 0)
        {
            ii42_segment_pages_write_lexical_catalog(
                index_relation,
                next_manifest->manifest_id,
                old_manifest->vocab_size,
                lexical_term_count,
                lexical_terms,
                cleanup,
                reuse_arena,
                &lexical_catalog
            );
        }
        ii42_segment_pages_write_cow_lexicon_append(
            index_relation,
            build_root,
            old_manifest,
            next_manifest,
            lexical_terms,
            lexical_term_count,
            cleanup,
            reuse_arena
        );
        status = ii42_segment_pages_open_term_cow(
            index_relation,
            &old_manifest->term_directory,
            build_root->published_block_high_watermark,
            old_manifest->manifest_id,
            &loader
        );
        if (status == II42_OK)
        {
            status = ii42_term_cow_build_external_append_patch(
                &loader.root_object.ref,
                old_manifest,
                next_manifest,
                &payload_view,
                ii42_segment_object_ref_is_zero(&lexical_catalog)
                    ? NULL
                    : &lexical_catalog,
                ii42_segment_pages_load_term_cow_object,
                &loader,
                &cleanup->term_cow_tree,
                &update_stats
            );
        }
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term-directory append patch",
                status
            );
        }
        if (has_document_updates &&
            old_manifest->document_slot_count > 0)
        {
            status = ii42_segment_pages_open_document_cow(
                index_relation,
                &old_manifest->document_directory,
                build_root->published_block_high_watermark,
                old_manifest->manifest_id,
                &document_loader
            );
        }
        if (status == II42_OK && has_document_updates)
        {
            status = ii42_segment_pages_build_document_updates(
                new_payload,
                old_manifest->document_slot_count,
                next_manifest->document_slot_count,
                old_manifest->document_slot_count > 0
                    ? ii42_segment_pages_load_document_cow_object
                    : NULL,
                old_manifest->document_slot_count > 0
                    ? &document_loader
                    : NULL,
                old_manifest->document_slot_count > 0
                    ? &document_loader.root_object.ref
                    : NULL,
                &document_updates,
                &document_update_count
            );
        }
        if (status == II42_OK && has_document_updates &&
            old_manifest->document_slot_count == 0)
        {
            status = ii42_document_cow_tree_build(
                document_updates,
                document_update_count,
                next_manifest->manifest_id,
                &cleanup->document_cow_tree
            );
        }
        else if (status == II42_OK && has_document_updates)
        {
            status = ii42_document_cow_build_external_patch(
                &document_loader.root_object.ref,
                old_manifest->document_slot_count,
                next_manifest->document_slot_count,
                document_updates,
                document_update_count,
                next_manifest->manifest_id,
                ii42_segment_pages_load_document_cow_object,
                &document_loader,
                &cleanup->document_cow_tree,
                &document_update_stats
            );
        }
        free(document_updates);
        document_updates = NULL;
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW document-directory append patch",
                status
            );
        }
        ii42_segment_pages_write_payload(
            index_relation,
            next_manifest,
            new_descriptor,
            new_payload,
            cleanup,
            reuse_arena
        );
        if (cleanup->term_cow_tree.object_count > 0)
        {
            ii42_segment_pages_write_term_cow_objects_internal(
                index_relation,
                &cleanup->term_cow_tree,
                1,
                next_manifest->manifest_id,
                reuse_arena,
                &next_manifest->term_directory
            );
        }
        else
        {
            status = ii42_term_cow_ref_as_segment_object_ref(
                &cleanup->term_cow_tree.root,
                &next_manifest->term_directory
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "reused COW term root",
                    status
                );
            }
        }
        if (has_document_updates)
        {
            ii42_segment_pages_write_document_cow_objects_internal(
                index_relation,
                &cleanup->document_cow_tree,
                next_manifest->manifest_id,
                reuse_arena,
                &next_manifest->document_directory
            );
        }
        else
        {
            next_manifest->document_directory =
                old_manifest->document_directory;
        }
        next_manifest->flags &=
            ~II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY;
        next_manifest->flags |=
            II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY |
            II42_SEGMENT_MANIFEST_FLAG_DOCUMENT_DIRECTORY;
        ii42_segment_pages_prepare_retired_ranges(
            build_root,
            old_manifest,
            0,
            0,
            &cleanup->term_cow_tree,
            has_document_updates ? &cleanup->document_cow_tree : NULL,
            lexical_term_count > 0 ? &cleanup->lexicon_cow_tree : NULL,
            retired_l0,
            reuse_arena,
            &result,
            next_manifest
        );
        ii42_segment_pages_write_manifest(
            index_relation,
            next_manifest,
            cleanup,
            NULL,
            &result.manifest
        );
        result.published_block_high_watermark =
            RelationGetNumberOfBlocks(index_relation);
        if (reuse_arena != NULL &&
            reuse_arena->allocator.allocated_block_count > UINT32_MAX)
        {
            ereport(
                ERROR,
                (errmsg("ii42 reused block count exceeds uint32"))
            );
        }
        result.reused_block_count = reuse_arena == NULL
            ? 0
            : (uint32)
                reuse_arena->allocator.allocated_block_count;
        status = ii42_segment_manifest_validate_published(
            next_manifest,
            &result.manifest,
            result.published_block_high_watermark
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW published manifest closure",
                status
            );
        }
        *result_out = result;
        ii42_segment_bundle_write_cleanup_free(cleanup);
    }
    PG_CATCH();
    {
        free(document_updates);
        ii42_segment_bundle_write_cleanup_free(cleanup);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_require_cow_replace(
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    const ii42_segment_manifest *next_manifest,
    uint32 first_segment_index,
    uint32 replaced_segment_count,
    const ii42_segment_payload *replaced_payloads,
    uint32 replaced_payload_count,
    const ii42_segment_payload *replacement_payload
)
{
    const ii42_segment_descriptor *replacement_descriptor;
    uint32 replaced_end;
    uint32 segment_index;
    ii42_status status;

    if (build_root == NULL || old_manifest == NULL ||
        next_manifest == NULL || replaced_payloads == NULL ||
        replacement_payload == NULL || replaced_segment_count < 2 ||
        replaced_payload_count != replaced_segment_count ||
        first_segment_index >= old_manifest->segment_count ||
        replaced_segment_count >
            old_manifest->segment_count - first_segment_index)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW segment replacement")));
    }
    status = ii42_segment_read_root_validate(build_root);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("read root", status);
    }
    status = ii42_segment_manifest_validate_published(
        old_manifest,
        &build_root->manifest,
        build_root->published_block_high_watermark
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW replacement ancestor manifest",
            status
        );
    }
    replaced_end = first_segment_index + replaced_segment_count;
    if (build_root->root_id != old_manifest->manifest_id ||
        (old_manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) == 0 ||
        (old_manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY) != 0 ||
        next_manifest->manifest_id != build_root->next_segment_id ||
        next_manifest->parent_manifest_id != old_manifest->manifest_id ||
        next_manifest->segment_count !=
            old_manifest->segment_count - replaced_segment_count + 1 ||
        next_manifest->segments == NULL ||
        next_manifest->flags !=
            (old_manifest->flags &
             ~(II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY |
               II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY)) ||
        next_manifest->max_sequence != old_manifest->max_sequence ||
        next_manifest->statistics_epoch !=
            old_manifest->statistics_epoch ||
        next_manifest->visible_document_count !=
            old_manifest->visible_document_count ||
        next_manifest->document_slot_count !=
            old_manifest->document_slot_count ||
        next_manifest->total_document_length !=
            old_manifest->total_document_length ||
        next_manifest->reclaim_before_sequence !=
            old_manifest->reclaim_before_sequence ||
        next_manifest->vocab_size != old_manifest->vocab_size ||
        !ii42_segment_object_refs_equal(
            &next_manifest->query_contract,
            &old_manifest->query_contract) ||
        memcmp(
            next_manifest->contract_hash,
            old_manifest->contract_hash,
            II42_SEGMENT_CONTRACT_HASH_BYTES
        ) != 0 ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->term_directory) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->neutral_fold,
            &old_manifest->neutral_fold) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->impact_fold,
            &old_manifest->impact_fold) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->document_directory,
            &old_manifest->document_directory) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->lexicon_lookup,
            &old_manifest->lexicon_lookup) ||
        next_manifest->lexicon_hash_seed !=
            old_manifest->lexicon_hash_seed ||
        next_manifest->neutral_fold_coverage !=
            old_manifest->neutral_fold_coverage ||
        next_manifest->impact_fold_coverage !=
            old_manifest->impact_fold_coverage ||
        next_manifest->impact_statistics_epoch !=
            old_manifest->impact_statistics_epoch ||
        next_manifest->doc_frequencies != NULL)
    {
        ereport(
            ERROR,
            (errmsg("invalid ii42 COW replacement transition"))
        );
    }
    for (segment_index = 0;
         segment_index < first_segment_index;
         segment_index++)
    {
        if (!ii42_segment_descriptor_equal(
                &old_manifest->segments[segment_index],
                &next_manifest->segments[segment_index]))
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW replacement prefix changed"))
            );
        }
    }
    for (segment_index = replaced_end;
         segment_index < old_manifest->segment_count;
         segment_index++)
    {
        uint32 next_segment_index =
            segment_index - replaced_segment_count + 1;

        if (!ii42_segment_descriptor_equal(
                &old_manifest->segments[segment_index],
                &next_manifest->segments[next_segment_index]))
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW replacement suffix changed"))
            );
        }
    }

    replacement_descriptor =
        &next_manifest->segments[first_segment_index];
    if (replacement_descriptor->segment_id !=
            next_manifest->manifest_id ||
        replacement_descriptor->start_block != 0 ||
        replacement_descriptor->block_count != 0 ||
        replacement_descriptor->payload_bytes != 0 ||
        replacement_descriptor->payload_checksum != 0 ||
        replacement_descriptor->payload_owner_manifest_id != 0)
    {
        ereport(
            ERROR,
            (errmsg("invalid ii42 COW replacement descriptor"))
        );
    }
    status = ii42_segment_payload_validate(
        replacement_payload,
        next_manifest,
        replacement_descriptor
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW replacement payload",
            status
        );
    }
}

void
ii42_segment_pages_write_cow_replace(
    Relation index_relation,
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    ii42_segment_manifest *next_manifest,
    uint32 first_segment_index,
    uint32 replaced_segment_count,
    const ii42_segment_payload *replaced_payloads,
    uint32 replaced_payload_count,
    const ii42_segment_payload *replacement_payload,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_cow_result *result_out
)
{
    ii42_segment_bundle_write_cleanup *cleanup;
    ii42_term_cow_page_loader_context loader;
    ii42_term_cow_update_stats update_stats;
    ii42_segment_cow_result result;
    ii42_segment_payload_view payload_view;
    ii42_segment_descriptor *replacement_descriptor;
    ii42_status status;

    if (index_relation == NULL || result_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW replacement write")));
    }
    ii42_segment_pages_require_cow_replace(
        build_root,
        old_manifest,
        next_manifest,
        first_segment_index,
        replaced_segment_count,
        replaced_payloads,
        replaced_payload_count,
        replacement_payload
    );
    cleanup = palloc0(sizeof(*cleanup));
    ii42_term_directory_init(&cleanup->term_directory);
    ii42_term_cow_tree_init(&cleanup->term_cow_tree);
    ii42_document_cow_tree_init(&cleanup->document_cow_tree);
    memset(&loader, 0, sizeof(loader));
    memset(&update_stats, 0, sizeof(update_stats));
    memset(&result, 0, sizeof(result));
    replacement_descriptor =
        &next_manifest->segments[first_segment_index];
    ii42_segment_payload_as_view(
        replacement_payload,
        &payload_view
    );

    PG_TRY();
    {
        cleanup->payload_views = palloc0(
            (Size) replaced_payload_count *
            sizeof(*cleanup->payload_views)
        );
        for (uint32 payload_index = 0;
             payload_index < replaced_payload_count;
             payload_index++)
        {
            ii42_segment_payload_as_view(
                &replaced_payloads[payload_index],
                &cleanup->payload_views[payload_index]
            );
        }
        status = ii42_segment_pages_open_term_cow(
            index_relation,
            &old_manifest->term_directory,
            build_root->published_block_high_watermark,
            old_manifest->manifest_id,
            &loader
        );
        if (status == II42_OK)
        {
            status = ii42_term_cow_build_external_replace_patch(
                &loader.root_object.ref,
                old_manifest,
                next_manifest,
                first_segment_index,
                cleanup->payload_views,
                replaced_payload_count,
                &payload_view,
                ii42_segment_pages_load_term_cow_object,
                &loader,
                &cleanup->term_cow_tree,
                &update_stats
            );
        }
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term-directory replacement patch",
                status
            );
        }
        ii42_segment_pages_write_payload(
            index_relation,
            next_manifest,
            replacement_descriptor,
            replacement_payload,
            cleanup,
            reuse_arena
        );
        if (cleanup->term_cow_tree.object_count > 0)
        {
            ii42_segment_pages_write_term_cow_objects_internal(
                index_relation,
                &cleanup->term_cow_tree,
                1,
                next_manifest->manifest_id,
                reuse_arena,
                &next_manifest->term_directory
            );
        }
        else
        {
            status = ii42_term_cow_ref_as_segment_object_ref(
                &cleanup->term_cow_tree.root,
                &next_manifest->term_directory
            );
            if (status != II42_OK)
            {
                ii42_segment_pages_report_codec_error(
                    "reused COW replacement root",
                    status
                );
            }
        }
        next_manifest->flags &=
            ~II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY;
        next_manifest->flags |=
            II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY;
        free(next_manifest->doc_frequencies);
        next_manifest->doc_frequencies = NULL;
        ii42_segment_pages_prepare_retired_ranges(
            build_root,
            old_manifest,
            first_segment_index,
            replaced_segment_count,
            &cleanup->term_cow_tree,
            NULL,
            NULL,
            NULL,
            reuse_arena,
            &result,
            next_manifest
        );
        ii42_segment_pages_write_manifest(
            index_relation,
            next_manifest,
            cleanup,
            NULL,
            &result.manifest
        );
        result.published_block_high_watermark =
            RelationGetNumberOfBlocks(index_relation);
        if (reuse_arena != NULL &&
            reuse_arena->allocator.allocated_block_count > UINT32_MAX)
        {
            ereport(
                ERROR,
                (errmsg("ii42 reused block count exceeds uint32"))
            );
        }
        result.reused_block_count = reuse_arena == NULL
            ? 0
            : (uint32)
                reuse_arena->allocator.allocated_block_count;
        status = ii42_segment_manifest_validate_published(
            next_manifest,
            &result.manifest,
            result.published_block_high_watermark
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW replacement manifest closure",
                status
            );
        }
        *result_out = result;
        ii42_segment_bundle_write_cleanup_free(cleanup);
    }
    PG_CATCH();
    {
        ii42_segment_bundle_write_cleanup_free(cleanup);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

static void
ii42_segment_pages_require_cow_term_fold(
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    const ii42_segment_manifest *next_manifest,
    uint32 term_id,
    bool impact,
    ii42_term_cow_neutral_fold_level fold_level,
    const ii42_term_fold_bundle *fold_bundle
)
{
    uint64 coverage_sequence;
    ii42_status status;

    if (build_root == NULL || old_manifest == NULL ||
        next_manifest == NULL || fold_bundle == NULL ||
        fold_bundle->run_count == 0 ||
        term_id >= old_manifest->vocab_size ||
        (!impact &&
         fold_level != II42_TERM_COW_NEUTRAL_FOLD_MAJOR &&
         fold_level != II42_TERM_COW_NEUTRAL_FOLD_MINOR))
    {
        ereport(ERROR, (errmsg("invalid ii42 COW term fold")));
    }
    status = ii42_segment_read_root_validate(build_root);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error("read root", status);
    }
    status = ii42_segment_manifest_validate_published(
        old_manifest,
        &build_root->manifest,
        build_root->published_block_high_watermark
    );
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW fold ancestor manifest",
            status
        );
    }
    status = ii42_term_fold_bundle_validate(fold_bundle);
    if (status != II42_OK)
    {
        ii42_segment_pages_report_codec_error(
            "COW term fold bundle",
            status
        );
    }
    coverage_sequence = fold_bundle->runs[0].coverage_sequence;
    if (build_root->root_id != old_manifest->manifest_id ||
        (old_manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY) == 0 ||
        (old_manifest->flags &
         II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY) != 0 ||
        next_manifest->manifest_id != build_root->next_segment_id ||
        next_manifest->parent_manifest_id != old_manifest->manifest_id ||
        next_manifest->segment_count != old_manifest->segment_count ||
        (next_manifest->segment_count > 0 &&
         next_manifest->segments == NULL) ||
        next_manifest->flags !=
            (old_manifest->flags &
             ~(II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY |
               II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY)) ||
        next_manifest->max_sequence != old_manifest->max_sequence ||
        next_manifest->statistics_epoch !=
            old_manifest->statistics_epoch ||
        next_manifest->visible_document_count !=
            old_manifest->visible_document_count ||
        next_manifest->document_slot_count !=
            old_manifest->document_slot_count ||
        next_manifest->total_document_length !=
            old_manifest->total_document_length ||
        next_manifest->reclaim_before_sequence !=
            old_manifest->reclaim_before_sequence ||
        next_manifest->vocab_size != old_manifest->vocab_size ||
        !ii42_segment_object_refs_equal(
            &next_manifest->query_contract,
            &old_manifest->query_contract) ||
        memcmp(
            next_manifest->contract_hash,
            old_manifest->contract_hash,
            II42_SEGMENT_CONTRACT_HASH_BYTES
        ) != 0 ||
        !ii42_segment_object_ref_is_zero(
            &next_manifest->term_directory) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->neutral_fold,
            &old_manifest->neutral_fold) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->impact_fold,
            &old_manifest->impact_fold) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->document_directory,
            &old_manifest->document_directory) ||
        !ii42_segment_object_refs_equal(
            &next_manifest->lexicon_lookup,
            &old_manifest->lexicon_lookup) ||
        next_manifest->lexicon_hash_seed !=
            old_manifest->lexicon_hash_seed ||
        next_manifest->neutral_fold_coverage !=
            old_manifest->neutral_fold_coverage ||
        next_manifest->impact_fold_coverage !=
            old_manifest->impact_fold_coverage ||
        next_manifest->impact_statistics_epoch !=
            old_manifest->impact_statistics_epoch ||
        next_manifest->doc_frequencies != NULL ||
        fold_bundle->object_kind != (impact
            ? II42_SEGMENT_OBJECT_IMPACT_FOLD
            : II42_SEGMENT_OBJECT_NEUTRAL_FOLD) ||
        fold_bundle->owner_manifest_id != next_manifest->manifest_id ||
        (impact &&
         (build_root->active_l0.record_count != 0 ||
          build_root->pending_l0.record_count != 0 ||
          fold_bundle->statistics_epoch !=
            old_manifest->statistics_epoch)) ||
        coverage_sequence == 0 ||
        coverage_sequence > old_manifest->max_sequence)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW fold transition")));
    }
    for (uint32 segment_index = 0;
         segment_index < old_manifest->segment_count;
         segment_index++)
    {
        if (!ii42_segment_descriptor_equal(
                &old_manifest->segments[segment_index],
                &next_manifest->segments[segment_index]))
        {
            ereport(ERROR, (errmsg("ii42 COW fold segment set changed")));
        }
    }
    for (uint32 run_index = 0;
         run_index < fold_bundle->run_count;
         run_index++)
    {
        const ii42_term_fold_run *run =
            &fold_bundle->runs[run_index];

        if (run->term_id != term_id ||
            run->coverage_sequence != coverage_sequence)
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW fold bundle spans multiple terms"))
            );
        }
    }
}

static void
ii42_segment_pages_write_cow_term_fold(
    Relation index_relation,
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    ii42_segment_manifest *next_manifest,
    uint32 term_id,
    bool impact,
    ii42_term_cow_neutral_fold_level fold_level,
    const ii42_term_fold_bundle *fold_bundle,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_cow_result *result_out
)
{
    ii42_segment_bundle_write_cleanup *cleanup;
    ii42_term_cow_page_loader_context loader;
    ii42_term_cow_update_stats update_stats;
    ii42_segment_cow_result result;
    ii42_segment_object_ref fold_ref;
    ii42_segment_read_root next_root;
    ii42_segment_manifest checked_manifest;
    ii42_term_fold_bundle checked_fold;
    uint64 fold_checksum = 0;
    size_t fold_size = 0;
    ii42_status status;

    if (index_relation == NULL || result_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 COW term fold write")));
    }
    ii42_segment_pages_require_cow_term_fold(
        build_root,
        old_manifest,
        next_manifest,
        term_id,
        impact,
        fold_level,
        fold_bundle
    );
    cleanup = palloc0(sizeof(*cleanup));
    ii42_term_directory_init(&cleanup->term_directory);
    ii42_term_cow_tree_init(&cleanup->term_cow_tree);
    ii42_document_cow_tree_init(&cleanup->document_cow_tree);
    memset(&loader, 0, sizeof(loader));
    memset(&update_stats, 0, sizeof(update_stats));
    memset(&result, 0, sizeof(result));
    memset(&fold_ref, 0, sizeof(fold_ref));
    ii42_segment_manifest_init(&checked_manifest);
    ii42_term_fold_bundle_init(&checked_fold);

    PG_TRY();
    {
        status = ii42_term_fold_bundle_serialize(
            fold_bundle,
            &cleanup->serialized_bytes,
            &fold_size,
            &fold_checksum
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term fold bundle",
                status
            );
        }
        ii42_segment_pages_write_internal(
            index_relation,
            impact
                ? II42_SEGMENT_OBJECT_IMPACT_FOLD
                : II42_SEGMENT_OBJECT_NEUTRAL_FOLD,
            (uint64) term_id + 1,
            next_manifest->manifest_id,
            cleanup->serialized_bytes,
            fold_size,
            reuse_arena,
            &fold_ref
        );
        free(cleanup->serialized_bytes);
        cleanup->serialized_bytes = NULL;
        if (fold_ref.object_bytes != fold_size ||
            fold_ref.object_checksum != fold_checksum)
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW term fold identity mismatch"))
            );
        }

        status = ii42_segment_pages_open_term_cow(
            index_relation,
            &old_manifest->term_directory,
            build_root->published_block_high_watermark,
            old_manifest->manifest_id,
            &loader
        );
        if (status == II42_OK && impact)
        {
            status = ii42_term_cow_build_external_impact_fold_patch(
                &loader.root_object.ref,
                old_manifest,
                next_manifest->manifest_id,
                term_id,
                &fold_ref,
                fold_bundle->runs[0].coverage_sequence,
                fold_bundle->statistics_epoch,
                ii42_segment_pages_load_term_cow_object,
                &loader,
                &cleanup->term_cow_tree,
                &update_stats
            );
        }
        else if (status == II42_OK)
        {
            status = ii42_term_cow_build_external_neutral_fold_patch(
                &loader.root_object.ref,
                old_manifest,
                next_manifest->manifest_id,
                term_id,
                &fold_ref,
                fold_bundle->runs[0].coverage_sequence,
                fold_level,
                ii42_segment_pages_load_term_cow_object,
                &loader,
                &cleanup->term_cow_tree,
                &update_stats
            );
        }
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term fold term patch",
                status
            );
        }
        ii42_segment_pages_write_term_cow_objects_internal(
            index_relation,
            &cleanup->term_cow_tree,
            1,
            next_manifest->manifest_id,
            reuse_arena,
            &next_manifest->term_directory
        );
        next_manifest->flags &=
            ~II42_SEGMENT_MANIFEST_FLAG_TERM_DIRECTORY;
        next_manifest->flags |=
            II42_SEGMENT_MANIFEST_FLAG_COW_TERM_DIRECTORY;
        ii42_segment_pages_prepare_retired_ranges(
            build_root,
            old_manifest,
            0,
            0,
            &cleanup->term_cow_tree,
            NULL,
            NULL,
            NULL,
            reuse_arena,
            &result,
            next_manifest
        );
        ii42_segment_pages_write_manifest(
            index_relation,
            next_manifest,
            cleanup,
            NULL,
            &result.manifest
        );
        result.published_block_high_watermark =
            RelationGetNumberOfBlocks(index_relation);
        if (reuse_arena != NULL &&
            reuse_arena->allocator.allocated_block_count > UINT32_MAX)
        {
            ereport(
                ERROR,
                (errmsg("ii42 reused block count exceeds uint32"))
            );
        }
        result.reused_block_count = reuse_arena == NULL
            ? 0
            : (uint32)
                reuse_arena->allocator.allocated_block_count;
        status = ii42_segment_manifest_validate_published(
            next_manifest,
            &result.manifest,
            result.published_block_high_watermark
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term fold manifest closure",
                status
            );
        }

        next_root = *build_root;
        status = ii42_segment_read_root_replace_manifest(
            &next_root,
            &result.manifest,
            result.published_block_high_watermark
        );
        if (status != II42_OK)
        {
            ii42_segment_pages_report_codec_error(
                "COW term fold descendant root",
                status
            );
        }
        ii42_segment_pages_load_sealed_manifest(
            index_relation,
            &next_root,
            &checked_manifest
        );
        if (checked_manifest.manifest_id !=
                next_manifest->manifest_id ||
            !ii42_segment_object_refs_equal(
                &checked_manifest.term_directory,
                &next_manifest->term_directory))
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW term fold cold closure differs"))
            );
        }
        status = ii42_segment_pages_read_fold_bundle(
            index_relation,
            &next_root,
            &checked_manifest,
            &fold_ref,
            impact
                ? II42_SEGMENT_OBJECT_IMPACT_FOLD
                : II42_SEGMENT_OBJECT_NEUTRAL_FOLD,
            &checked_fold
        );
        if (status != II42_OK ||
            checked_fold.owner_manifest_id !=
                fold_bundle->owner_manifest_id ||
            checked_fold.statistics_epoch !=
                fold_bundle->statistics_epoch ||
            checked_fold.run_count != fold_bundle->run_count ||
            checked_fold.posting_count != fold_bundle->posting_count)
        {
            ereport(
                ERROR,
                (errmsg("ii42 COW term fold cold payload differs"))
            );
        }
        *result_out = result;
        ii42_term_fold_bundle_free(&checked_fold);
        ii42_segment_manifest_free(&checked_manifest);
        ii42_segment_bundle_write_cleanup_free(cleanup);
    }
    PG_CATCH();
    {
        ii42_term_fold_bundle_free(&checked_fold);
        ii42_segment_manifest_free(&checked_manifest);
        ii42_segment_bundle_write_cleanup_free(cleanup);
        PG_RE_THROW();
    }
    PG_END_TRY();
}

void
ii42_segment_pages_write_cow_neutral_fold(
    Relation index_relation,
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    ii42_segment_manifest *next_manifest,
    uint32 term_id,
    ii42_term_cow_neutral_fold_level fold_level,
    const ii42_term_fold_bundle *fold_bundle,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_cow_result *result_out
)
{
    ii42_segment_pages_write_cow_term_fold(
        index_relation,
        build_root,
        old_manifest,
        next_manifest,
        term_id,
        false,
        fold_level,
        fold_bundle,
        reuse_arena,
        result_out
    );
}

void
ii42_segment_pages_write_cow_impact_fold(
    Relation index_relation,
    const ii42_segment_read_root *build_root,
    const ii42_segment_manifest *old_manifest,
    ii42_segment_manifest *next_manifest,
    uint32 term_id,
    const ii42_term_fold_bundle *fold_bundle,
    ii42_segment_page_reuse_arena *reuse_arena,
    ii42_segment_cow_result *result_out
)
{
    ii42_segment_pages_write_cow_term_fold(
        index_relation,
        build_root,
        old_manifest,
        next_manifest,
        term_id,
        true,
        II42_TERM_COW_NEUTRAL_FOLD_MAJOR,
        fold_bundle,
        reuse_arena,
        result_out
    );
}
