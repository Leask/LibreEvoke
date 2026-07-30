#include "postgres.h"

#include "access/xlog.h"
#include "access/xloginsert.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/bufpage.h"
#include "storage/lmgr.h"
#include "utils/memutils.h"
#include "utils/rel.h"

#include "ii42_core.h"
#include "ii42_segment_pages.h"
#include "ii42_segments.h"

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
ii42_segment_page_ref_validate(
    const ii42_segment_page_ref *ref,
    BlockNumber relation_blocks
)
{
    uint32 expected_pages = 0;
    ii42_status status;

    if (ref == NULL ||
        ref->start_block == 0 ||
        ref->start_block == InvalidBlockNumber ||
        ref->object_id == 0 ||
        ref->owner_manifest_id == 0 ||
        ref->object_bytes == 0 ||
        ref->object_bytes > MaxAllocSize ||
        ref->object_checksum == 0)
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
ii42_segment_pages_write(
    Relation index_relation,
    ii42_segment_object_kind object_kind,
    uint64 object_id,
    uint64 owner_manifest_id,
    const uint8 *object_bytes,
    Size object_size,
    ii42_segment_page_ref *ref_out
)
{
    ii42_segment_page_ref ref;
    ii42_segment_page_header first_header;
    uint8 first_header_bytes[II42_SEGMENT_PAGE_HEADER_SIZE];
    uint32 page_count = 0;
    Size payload_capacity;
    Size consumed = 0;
    volatile bool extension_locked = false;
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
        LockRelationForExtension(index_relation, ExclusiveLock);
        extension_locked = true;
        ref.start_block = RelationGetNumberOfBlocks(index_relation);
        if (ref.start_block == 0 ||
            (uint64) ref.start_block + page_count > InvalidBlockNumber)
        {
            ereport(ERROR, (errmsg("ii42 segment page range is invalid")));
        }

        for (uint32 ordinal = 0; ordinal < page_count; ordinal++)
        {
            ii42_segment_page_header header;
            Buffer buffer;
            BlockNumber block_number;
            Page page;
            uint8 *page_content;
            Size remaining = object_size - consumed;
            Size used_bytes = Min(remaining, payload_capacity);

            buffer = ExtendBufferedRel(
                BMR_REL(index_relation),
                MAIN_FORKNUM,
                NULL,
                EB_LOCK_FIRST | EB_SKIP_EXTENSION_LOCK
            );
            block_number = BufferGetBlockNumber(buffer);
            if (block_number != ref.start_block + ordinal)
            {
                UnlockReleaseBuffer(buffer);
                ereport(
                    ERROR,
                    (errmsg("ii42 segment page chain is not contiguous"))
                );
            }

            page = BufferGetPage(buffer);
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
            START_CRIT_SECTION();
            ii42_segment_mark_buffer_dirty_with_wal(
                index_relation,
                buffer
            );
            END_CRIT_SECTION();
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

uint8 *
ii42_segment_pages_read(
    Relation index_relation,
    const ii42_segment_page_ref *ref,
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
