#include "postgres.h"

#include "storage/bufmgr.h"
#include "storage/bufpage.h"
#include "utils/builtins.h"
#include "utils/rel.h"

#include "ii42_am_meta.h"

StaticAssertDecl(
    sizeof(ii42_am_meta_page) <= BLCKSZ - MAXALIGN(SizeOfPageHeaderData),
    "ii42 metapage payload exceeds one PostgreSQL page"
);

bool
ii42_am_meta_uses_convergent_segment_storage(
    const ii42_am_meta_page *meta
)
{
    return meta != NULL &&
        meta->storage_version == II42_AM_STORAGE_CONVERGENT_SEGMENTS;
}

void
ii42_am_require_convergent_segment_storage(
    const ii42_am_meta_page *meta
)
{
    if (ii42_am_meta_uses_convergent_segment_storage(meta))
    {
        return;
    }

    ereport(
        ERROR,
        (
            errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
            errmsg("unsupported ii42 index storage layout"),
            errdetail(
                "Storage version %u is not part of the current product path.",
                meta == NULL ? 0 : meta->storage_version
            ),
            errhint("REINDEX the ii42 index to publish page-native v3 storage.")
        )
    );
}

ii42_status
ii42_am_segment_read_root_from_meta(
    const ii42_am_meta_page *meta,
    ii42_segment_read_root *root_out
)
{
    if (!ii42_am_meta_uses_convergent_segment_storage(meta) ||
        root_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    return ii42_segment_read_root_deserialize(
        meta->segment_read_root_bytes,
        sizeof(meta->segment_read_root_bytes),
        root_out
    );
}

BlockNumber
ii42_am_relation_nblocks(Relation indexRelation)
{
    BlockNumber nblocks;

    nblocks = RelationGetNumberOfBlocks(indexRelation);
    if (nblocks != 0)
    {
        return nblocks;
    }

    /*
     * Full rewrites truncate then extend the relation. The smgr nblocks cache
     * can transiently retain the post-truncate zero size after new pages are
     * visible. Close/reopen only on this rare zero-size path, so normal query
     * scans keep the cheap cached nblocks check.
     */
    RelationCloseSmgr(indexRelation);
    return RelationGetNumberOfBlocks(indexRelation);
}

void
ii42_am_payload_health(
    Relation indexRelation,
    const ii42_am_meta_page *meta,
    ii42_am_payload_health_state *health_out
)
{
    ii42_segment_read_root root;
    BlockNumber nblocks;
    ii42_status status;

    memset(health_out, 0, sizeof(*health_out));
    health_out->status = "ok";
    health_out->reason = "ok";
    if (meta == NULL ||
        !ii42_am_meta_uses_convergent_segment_storage(meta))
    {
        health_out->corrupt = true;
        health_out->rebuild_required = true;
        health_out->status = "corrupt";
        health_out->reason = meta == NULL
            ? "missing_meta"
            : "unsupported_storage_layout";
        return;
    }

    nblocks = ii42_am_relation_nblocks(indexRelation);
    status = ii42_am_segment_read_root_from_meta(meta, &root);
    health_out->capacity_bytes =
        (uint64) nblocks * (uint64) BLCKSZ;
    if (status != II42_OK)
    {
        health_out->corrupt = true;
        health_out->rebuild_required = true;
        health_out->status = "corrupt";
        health_out->reason = "invalid_segment_read_root";
        return;
    }
    health_out->expected_bytes =
        (uint64) root.published_block_high_watermark *
        (uint64) BLCKSZ;
    if (root.published_block_high_watermark > (uint32) nblocks)
    {
        health_out->corrupt = true;
        health_out->rebuild_required = true;
        health_out->status = "corrupt";
        health_out->reason = "segment_root_out_of_bounds";
        return;
    }
    if ((meta->flags & II42_AM_FLAG_CORRUPT) != 0)
    {
        health_out->corrupt = true;
        health_out->rebuild_required = true;
        health_out->status = "corrupt";
        health_out->reason = "marked_corrupt";
        return;
    }
    if ((meta->flags & II42_AM_FLAG_REBUILD_REQUIRED) != 0)
    {
        health_out->rebuild_required = true;
        health_out->status = "rebuild_required";
        health_out->reason = "marked_rebuild_required";
        return;
    }
    if ((meta->flags & II42_AM_FLAG_STALE) != 0)
    {
        health_out->rebuild_required = true;
        health_out->status = "stale";
        health_out->reason = "stale";
    }
}

static void
ii42_am_normalize_meta_storage(
    ii42_am_meta_page *meta,
    BlockNumber nblocks
)
{
    ii42_segment_read_root read_root;
    ii42_status root_status;

    if (meta == NULL)
    {
        return;
    }
    if (ii42_am_meta_uses_convergent_segment_storage(meta))
    {
        /*
         * The fixed root blob is the only physical authority in v3. Retired
         * fixed-layout fields must not silently describe a second
         * base/delta/semantic layout beside it. Pending counters are
         * non-physical manual-mode debt: manual writes leave the root
         * unchanged while reporting that an explicit refresh is required.
         */
        if (meta->tid_bytes_len != 0 ||
            meta->index_bytes_len != 0 ||
            meta->delta_record_count != 0 ||
            meta->delta_bytes_len != 0 ||
            meta->active_generation != 0 ||
            meta->active_start_blkno != 0 ||
            meta->active_data_pages != 0 ||
            meta->delta_start_blkno != 0 ||
            meta->delta_data_pages != 0 ||
            meta->semantic_start_blkno != 0 ||
            meta->semantic_data_pages != 0 ||
            meta->semantic_record_count != 0 ||
            meta->semantic_bytes_len != 0 ||
            meta->semantic_signature[0] != '\0')
        {
            meta->flags |= II42_AM_FLAG_CORRUPT |
                II42_AM_FLAG_REBUILD_REQUIRED;
            return;
        }
        root_status = ii42_am_segment_read_root_from_meta(
            meta,
            &read_root
        );
        if (root_status != II42_OK ||
            read_root.published_block_high_watermark >
                (uint32) nblocks)
        {
            meta->flags |= II42_AM_FLAG_CORRUPT |
                II42_AM_FLAG_REBUILD_REQUIRED;
        }
        return;
    }

    meta->flags |= II42_AM_FLAG_REBUILD_REQUIRED;
}

void
ii42_am_read_meta(
    Relation indexRelation,
    ii42_am_meta_page *meta_out
)
{
    Buffer buffer;
    Page page;
    ii42_am_meta_page *meta;

    if (ii42_am_relation_nblocks(indexRelation) == 0)
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "ii42 index relation %u (%s) is empty",
                    RelationGetRelid(indexRelation),
                    RelationGetRelationName(indexRelation)
                )
            )
        );
    }

    buffer = ReadBufferExtended(indexRelation, MAIN_FORKNUM, 0, RBM_NORMAL, NULL);
    LockBuffer(buffer, BUFFER_LOCK_SHARE);
    page = BufferGetPage(buffer);
    meta = (ii42_am_meta_page *) PageGetContents(page);

    if (meta->magic != II42_AM_MAGIC ||
        meta->version != II42_AM_VERSION ||
        meta->page_kind != II42_AM_PAGE_META)
    {
        uint32 magic = meta->magic;
        uint32 version = meta->version;
        uint32 page_kind = meta->page_kind;
        Oid relid = RelationGetRelid(indexRelation);
        const char *relname = RelationGetRelationName(indexRelation);

        UnlockReleaseBuffer(buffer);
        ereport(
            ERROR,
            (
                errmsg(
                    "invalid ii42 index metapage for relation %u (%s): "
                    "magic=%u version=%u page_kind=%u",
                    relid,
                    relname != NULL ? relname : "<unknown>",
                    magic,
                    version,
                    page_kind
                )
            )
        );
    }

    *meta_out = *meta;
    ii42_am_normalize_meta_storage(
        meta_out,
        ii42_am_relation_nblocks(indexRelation)
    );
    UnlockReleaseBuffer(buffer);
}

bool
ii42_am_meta_has_pending_maintenance(
    const ii42_am_meta_page *meta
)
{
    return meta != NULL &&
        (meta->pending_write_tuples > 0 || meta->pending_delete_tuples > 0);
}
