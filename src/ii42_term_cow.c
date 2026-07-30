#include "ii42_term_cow.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define II42_TERM_COW_MAGIC UINT32_C(0x574F4332)
#define II42_TERM_COW_VERSION UINT16_C(2)
#define II42_TERM_COW_HEADER_SIZE 64U
#define II42_TERM_COW_CHECKSUM_OFFSET 56U
#define II42_TERM_COW_CHILD_SIZE 56U
#define II42_TERM_COW_RECORD_SIZE 80U
#define II42_TERM_COW_EXTENT_SIZE 32U

typedef struct ii42_term_cow_build_ref
{
    uint64_t key;
    ii42_term_cow_ref ref;
} ii42_term_cow_build_ref;

static void
ii42_term_cow_write_u16(uint8_t *dst, uint16_t value)
{
    dst[0] = (uint8_t) (value & UINT16_C(0x00ff));
    dst[1] = (uint8_t) ((value >> 8) & UINT16_C(0x00ff));
}

static uint16_t
ii42_term_cow_read_u16(const uint8_t *src)
{
    return (uint16_t) src[0] |
        (uint16_t) ((uint16_t) src[1] << 8);
}

static void
ii42_term_cow_write_u32(uint8_t *dst, uint32_t value)
{
    dst[0] = (uint8_t) (value & UINT32_C(0xff));
    dst[1] = (uint8_t) ((value >> 8) & UINT32_C(0xff));
    dst[2] = (uint8_t) ((value >> 16) & UINT32_C(0xff));
    dst[3] = (uint8_t) ((value >> 24) & UINT32_C(0xff));
}

static uint32_t
ii42_term_cow_read_u32(const uint8_t *src)
{
    return (uint32_t) src[0] |
        ((uint32_t) src[1] << 8) |
        ((uint32_t) src[2] << 16) |
        ((uint32_t) src[3] << 24);
}

static void
ii42_term_cow_write_u64(uint8_t *dst, uint64_t value)
{
    for (uint32_t byte_index = 0; byte_index < 8; byte_index++)
    {
        dst[byte_index] = (uint8_t) (
            (value >> (byte_index * 8)) & UINT64_C(0xff)
        );
    }
}

static uint64_t
ii42_term_cow_read_u64(const uint8_t *src)
{
    uint64_t value = 0;

    for (uint32_t byte_index = 0; byte_index < 8; byte_index++)
    {
        value |= (uint64_t) src[byte_index] << (byte_index * 8);
    }
    return value;
}

static uint64_t
ii42_term_cow_checksum(const uint8_t *bytes, size_t size)
{
    uint64_t checksum = UINT64_C(14695981039346656037);

    for (size_t index = 0; index < size; index++)
    {
        uint8_t value =
            index >= II42_TERM_COW_CHECKSUM_OFFSET &&
            index < II42_TERM_COW_CHECKSUM_OFFSET + sizeof(uint64_t)
                ? 0
                : bytes[index];

        checksum ^= value;
        checksum *= UINT64_C(1099511628211);
    }
    return checksum;
}

static bool
ii42_term_cow_ref_valid(const ii42_term_cow_ref *ref)
{
    bool has_locator;

    if (ref == NULL ||
        (ref->kind != II42_TERM_COW_OBJECT_NODE &&
         ref->kind != II42_TERM_COW_OBJECT_LEAF) ||
        ref->reserved != 0 ||
        ref->object_id == 0 ||
        ref->checksum == 0 ||
        ref->blob_checksum == 0)
    {
        return false;
    }
    has_locator =
        ref->start_block != 0 ||
        ref->page_count != 0 ||
        ref->owner_manifest_id != 0;
    if (!has_locator)
    {
        return ref->start_block == 0 &&
            ref->page_count == 0 &&
            ref->owner_manifest_id == 0;
    }
    return ref->start_block != UINT32_MAX &&
        ref->page_count != 0 &&
        ref->owner_manifest_id != 0 &&
        ref->object_bytes != 0 &&
        (uint64_t) ref->start_block + ref->page_count <= UINT32_MAX;
}

static bool
ii42_term_cow_ref_is_unbound(const ii42_term_cow_ref *ref)
{
    return ref != NULL &&
        ref->start_block == 0 &&
        ref->page_count == 0 &&
        ref->owner_manifest_id == 0;
}

static bool
ii42_term_cow_refs_equal(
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

static bool
ii42_term_cow_fold_ref_absent(const ii42_term_cow_fold_ref *ref)
{
    return ref != NULL && ref->object_id == 0 && ref->checksum == 0;
}

static bool
ii42_term_cow_fold_ref_valid(const ii42_term_cow_fold_ref *ref)
{
    return ref != NULL && ref->object_id != 0 && ref->checksum != 0;
}

static bool
ii42_term_cow_extent_kind_valid(ii42_posting_extent_kind kind)
{
    return kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL ||
        kind == II42_POSTING_EXTENT_SEMANTIC_IMPACT ||
        kind == II42_POSTING_EXTENT_LEXICAL_IMPACT;
}

static ii42_status
ii42_term_cow_record_validate(const ii42_term_cow_record *record)
{
    bool has_neutral;
    bool has_impact;

    if (record == NULL ||
        (record->flags &
         ~(II42_TERM_COW_RECORD_FLAG_NEUTRAL_FOLD |
           II42_TERM_COW_RECORD_FLAG_IMPACT_FOLD)) != 0 ||
        record->extent_count >
            II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM)
    {
        return II42_ERR_FORMAT;
    }
    has_neutral =
        (record->flags & II42_TERM_COW_RECORD_FLAG_NEUTRAL_FOLD) != 0;
    has_impact =
        (record->flags & II42_TERM_COW_RECORD_FLAG_IMPACT_FOLD) != 0;
    if (has_neutral !=
            ii42_term_cow_fold_ref_valid(&record->neutral_fold) ||
        (!has_neutral &&
         (!ii42_term_cow_fold_ref_absent(&record->neutral_fold) ||
          record->neutral_fold_coverage != 0)) ||
        has_impact !=
            ii42_term_cow_fold_ref_valid(&record->impact_fold) ||
        (!has_impact &&
         (!ii42_term_cow_fold_ref_absent(&record->impact_fold) ||
          record->impact_fold_coverage != 0 ||
          record->impact_statistics_epoch != 0)) ||
        (has_impact &&
         (!has_neutral || record->impact_statistics_epoch == 0)))
    {
        return II42_ERR_FORMAT;
    }

    for (uint32_t extent_index = 0;
         extent_index < record->extent_count;
         extent_index++)
    {
        const ii42_stable_term_extent *extent =
            &record->extents[extent_index];

        if (extent->segment_id == 0 ||
            !ii42_term_cow_extent_kind_valid(extent->kind) ||
            extent->posting_count == 0)
        {
            return II42_ERR_FORMAT;
        }
        if (extent_index > 0)
        {
            const ii42_stable_term_extent *previous =
                &record->extents[extent_index - 1];

            if (previous->segment_id > extent->segment_id ||
                (previous->segment_id == extent->segment_id &&
                 previous->posting_offset >= extent->posting_offset))
            {
                return II42_ERR_FORMAT;
            }
        }
    }
    for (uint32_t extent_index = record->extent_count;
         extent_index < II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM;
         extent_index++)
    {
        static const ii42_stable_term_extent zero_extent = {0};

        if (memcmp(
                &record->extents[extent_index],
                &zero_extent,
                sizeof(zero_extent)) != 0)
        {
            return II42_ERR_FORMAT;
        }
    }
    return II42_OK;
}

static ii42_status
ii42_term_cow_object_validate(const ii42_term_cow_object *object)
{
    if (object == NULL || !ii42_term_cow_ref_valid(&object->ref))
    {
        return II42_ERR_FORMAT;
    }
    if (object->ref.kind == II42_TERM_COW_OBJECT_NODE)
    {
        const ii42_term_cow_node *node = &object->value.node;

        if (node->level >= II42_TERM_COW_RADIX_LEVELS ||
            node->reserved != 0 ||
            node->child_count > II42_TERM_COW_RADIX_FANOUT)
        {
            return II42_ERR_FORMAT;
        }
        for (uint32_t child_index = 0;
             child_index < node->child_count;
             child_index++)
        {
            const ii42_term_cow_child *child =
                &node->children[child_index];
            ii42_term_cow_object_kind expected_kind =
                node->level == 0
                    ? II42_TERM_COW_OBJECT_LEAF
                    : II42_TERM_COW_OBJECT_NODE;

            if (child->slot >= II42_TERM_COW_RADIX_FANOUT ||
                child->reserved != 0 ||
                child->reserved2 != 0 ||
                child->ref.kind != expected_kind ||
                !ii42_term_cow_ref_valid(&child->ref) ||
                child->ref.object_id >= object->ref.object_id ||
                (child_index > 0 &&
                 node->children[child_index - 1].slot >= child->slot))
            {
                return II42_ERR_FORMAT;
            }
        }
        for (uint32_t child_index = node->child_count;
             child_index < II42_TERM_COW_RADIX_FANOUT;
             child_index++)
        {
            static const ii42_term_cow_child zero_child = {0};

            if (memcmp(
                    &node->children[child_index],
                    &zero_child,
                    sizeof(zero_child)) != 0)
            {
                return II42_ERR_FORMAT;
            }
        }
        return II42_OK;
    }
    else
    {
        const ii42_term_cow_leaf *leaf = &object->value.leaf;

        if (leaf->base_term_id % II42_TERM_COW_LEAF_TERMS != 0 ||
            leaf->record_count == 0 ||
            leaf->record_count > II42_TERM_COW_LEAF_TERMS)
        {
            return II42_ERR_FORMAT;
        }
        for (uint32_t record_index = 0;
             record_index < leaf->record_count;
             record_index++)
        {
            if (leaf->records[record_index].term_id !=
                    leaf->base_term_id + record_index ||
                ii42_term_cow_record_validate(
                    &leaf->records[record_index]) != II42_OK)
            {
                return II42_ERR_FORMAT;
            }
        }
        for (uint32_t record_index = leaf->record_count;
             record_index < II42_TERM_COW_LEAF_TERMS;
             record_index++)
        {
            static const ii42_term_cow_record zero_record = {0};

            if (memcmp(
                    &leaf->records[record_index],
                    &zero_record,
                    sizeof(zero_record)) != 0)
            {
                return II42_ERR_FORMAT;
            }
        }
        return II42_OK;
    }
}

static size_t
ii42_term_cow_object_size(const ii42_term_cow_object *object)
{
    if (object->ref.kind == II42_TERM_COW_OBJECT_NODE)
    {
        return II42_TERM_COW_HEADER_SIZE +
            (size_t) object->value.node.child_count *
                II42_TERM_COW_CHILD_SIZE;
    }
    return II42_TERM_COW_HEADER_SIZE +
        (size_t) object->value.leaf.record_count *
            II42_TERM_COW_RECORD_SIZE +
        (size_t) object->value.leaf.record_count *
            II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM *
            II42_TERM_COW_EXTENT_SIZE;
}

static void
ii42_term_cow_encode_child(
    uint8_t *bytes,
    const ii42_term_cow_child *child
)
{
    ii42_term_cow_write_u16(bytes + 0, child->slot);
    ii42_term_cow_write_u16(bytes + 2, (uint16_t) child->ref.kind);
    ii42_term_cow_write_u32(bytes + 4, child->ref.start_block);
    ii42_term_cow_write_u32(bytes + 8, child->ref.page_count);
    ii42_term_cow_write_u32(bytes + 12, child->ref.reserved);
    ii42_term_cow_write_u64(bytes + 16, child->ref.object_id);
    ii42_term_cow_write_u64(bytes + 24, child->ref.owner_manifest_id);
    ii42_term_cow_write_u64(bytes + 32, child->ref.object_bytes);
    ii42_term_cow_write_u64(bytes + 40, child->ref.checksum);
    ii42_term_cow_write_u64(bytes + 48, child->ref.blob_checksum);
}

static ii42_status
ii42_term_cow_object_encode(
    const ii42_term_cow_object *object,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    uint8_t *bytes;
    size_t size;

    if (bytes_out == NULL || size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    if (ii42_term_cow_object_validate(object) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }
    size = ii42_term_cow_object_size(object);
    bytes = calloc(size, 1);
    if (bytes == NULL)
    {
        return II42_ERR_NOMEM;
    }
    ii42_term_cow_write_u32(bytes + 0, II42_TERM_COW_MAGIC);
    ii42_term_cow_write_u16(bytes + 4, II42_TERM_COW_VERSION);
    ii42_term_cow_write_u16(bytes + 6, II42_TERM_COW_HEADER_SIZE);
    ii42_term_cow_write_u16(bytes + 8, (uint16_t) object->ref.kind);
    ii42_term_cow_write_u16(
        bytes + 10,
        object->ref.kind == II42_TERM_COW_OBJECT_NODE
            ? object->value.node.level
            : 0
    );
    ii42_term_cow_write_u32(
        bytes + 12,
        object->ref.kind == II42_TERM_COW_OBJECT_NODE
            ? object->value.node.child_count
            : object->value.leaf.record_count
    );
    ii42_term_cow_write_u64(bytes + 16, object->ref.object_id);
    ii42_term_cow_write_u64(
        bytes + 24,
        object->ref.kind == II42_TERM_COW_OBJECT_NODE
            ? object->value.node.prefix
            : object->value.leaf.base_term_id
    );
    ii42_term_cow_write_u64(bytes + 32, size);
    ii42_term_cow_write_u64(bytes + 56, object->ref.checksum);

    if (object->ref.kind == II42_TERM_COW_OBJECT_NODE)
    {
        for (uint32_t child_index = 0;
             child_index < object->value.node.child_count;
             child_index++)
        {
            uint8_t *child_bytes =
                bytes + II42_TERM_COW_HEADER_SIZE +
                (size_t) child_index * II42_TERM_COW_CHILD_SIZE;
            const ii42_term_cow_child *child =
                &object->value.node.children[child_index];

            ii42_term_cow_encode_child(child_bytes, child);
        }
    }
    else
    {
        size_t records_offset = II42_TERM_COW_HEADER_SIZE;
        size_t extents_offset =
            records_offset +
            (size_t) object->value.leaf.record_count *
                II42_TERM_COW_RECORD_SIZE;

        for (uint32_t record_index = 0;
             record_index < object->value.leaf.record_count;
             record_index++)
        {
            const ii42_term_cow_record *record =
                &object->value.leaf.records[record_index];
            uint8_t *record_bytes =
                bytes + records_offset +
                (size_t) record_index * II42_TERM_COW_RECORD_SIZE;

            ii42_term_cow_write_u32(record_bytes + 0, record->term_id);
            ii42_term_cow_write_u32(
                record_bytes + 4,
                record->raw_document_frequency
            );
            ii42_term_cow_write_u32(record_bytes + 8, record->flags);
            ii42_term_cow_write_u32(
                record_bytes + 12,
                record->extent_count
            );
            ii42_term_cow_write_u64(
                record_bytes + 16,
                record->neutral_fold_coverage
            );
            ii42_term_cow_write_u64(
                record_bytes + 24,
                record->impact_fold_coverage
            );
            ii42_term_cow_write_u64(
                record_bytes + 32,
                record->impact_statistics_epoch
            );
            ii42_term_cow_write_u64(
                record_bytes + 40,
                record->neutral_fold.object_id
            );
            ii42_term_cow_write_u64(
                record_bytes + 48,
                record->neutral_fold.checksum
            );
            ii42_term_cow_write_u64(
                record_bytes + 56,
                record->impact_fold.object_id
            );
            ii42_term_cow_write_u64(
                record_bytes + 64,
                record->impact_fold.checksum
            );

            for (uint32_t extent_index = 0;
                 extent_index < record->extent_count;
                 extent_index++)
            {
                const ii42_stable_term_extent *extent =
                    &record->extents[extent_index];
                uint8_t *extent_bytes =
                    bytes + extents_offset +
                    ((size_t) record_index *
                         II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM +
                     extent_index) * II42_TERM_COW_EXTENT_SIZE;

                ii42_term_cow_write_u64(
                    extent_bytes + 0,
                    extent->segment_id
                );
                ii42_term_cow_write_u32(
                    extent_bytes + 8,
                    (uint32_t) extent->kind
                );
                ii42_term_cow_write_u64(
                    extent_bytes + 16,
                    extent->posting_offset
                );
                ii42_term_cow_write_u64(
                    extent_bytes + 24,
                    extent->posting_count
                );
            }
        }
    }

    *bytes_out = bytes;
    *size_out = size;
    return II42_OK;
}

static ii42_status
ii42_term_cow_object_refresh_integrity(
    ii42_term_cow_object *object,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    uint8_t *bytes = NULL;
    size_t size = 0;
    ii42_status status;

    if (object == NULL || !ii42_term_cow_ref_is_unbound(&object->ref))
    {
        return II42_ERR_INVALID;
    }
    if (bytes_out != NULL)
    {
        *bytes_out = NULL;
    }
    if (size_out != NULL)
    {
        *size_out = 0;
    }

    object->ref.object_bytes = 0;
    object->ref.checksum = UINT64_C(1);
    object->ref.blob_checksum = UINT64_C(1);
    status = ii42_term_cow_object_encode(object, &bytes, &size);
    if (status != II42_OK)
    {
        return status;
    }
    object->ref.checksum = ii42_term_cow_checksum(bytes, size);
    free(bytes);
    bytes = NULL;
    if (object->ref.checksum == 0)
    {
        return II42_ERR_FORMAT;
    }

    status = ii42_term_cow_object_encode(object, &bytes, &size);
    if (status != II42_OK)
    {
        return status;
    }
    if (ii42_term_cow_checksum(bytes, size) != object->ref.checksum)
    {
        free(bytes);
        return II42_ERR_FORMAT;
    }
    object->ref.object_bytes = size;
    object->ref.blob_checksum =
        ii42_segment_blob_checksum(bytes, size);
    if (object->ref.blob_checksum == 0)
    {
        free(bytes);
        return II42_ERR_FORMAT;
    }

    if (bytes_out != NULL)
    {
        *bytes_out = bytes;
    }
    else
    {
        free(bytes);
    }
    if (size_out != NULL)
    {
        *size_out = size;
    }
    return II42_OK;
}

static const ii42_term_cow_object *
ii42_term_cow_tree_find_object(
    const ii42_term_cow_tree *tree,
    const ii42_term_cow_ref *ref
)
{
    const ii42_term_cow_object *object;

    if (tree == NULL || !ii42_term_cow_ref_valid(ref) ||
        ref->object_id > tree->object_count)
    {
        return NULL;
    }
    object = &tree->objects[ref->object_id - 1];
    if (object->ref.kind != ref->kind ||
        object->ref.object_id != ref->object_id ||
        object->ref.start_block != ref->start_block ||
        object->ref.page_count != ref->page_count ||
        object->ref.owner_manifest_id != ref->owner_manifest_id ||
        object->ref.object_bytes != ref->object_bytes ||
        object->ref.checksum != ref->checksum ||
        object->ref.blob_checksum != ref->blob_checksum)
    {
        return NULL;
    }
    return object;
}

static ii42_status
ii42_term_cow_tree_append_object(
    ii42_term_cow_tree *tree,
    ii42_term_cow_object *object,
    ii42_term_cow_ref *ref_out,
    size_t *written_bytes_out
)
{
    uint8_t *bytes = NULL;
    size_t size = 0;
    ii42_term_cow_object *resized;
    ii42_status status;

    if (tree == NULL || object == NULL || ref_out == NULL ||
        tree->next_object_id == 0 ||
        tree->next_object_id == UINT64_MAX)
    {
        return II42_ERR_INVALID;
    }
    object->ref.object_id = tree->next_object_id;
    status = ii42_term_cow_object_refresh_integrity(
        object,
        &bytes,
        &size
    );
    if (status != II42_OK)
    {
        return status;
    }
    free(bytes);

    if (tree->object_count == tree->object_capacity)
    {
        size_t next_capacity = tree->object_capacity == 0
            ? 16
            : tree->object_capacity * 2;

        if (next_capacity < tree->object_capacity ||
            next_capacity >
                SIZE_MAX / sizeof(*tree->objects))
        {
            return II42_ERR_RANGE;
        }
        resized = realloc(
            tree->objects,
            next_capacity * sizeof(*tree->objects)
        );
        if (resized == NULL)
        {
            return II42_ERR_NOMEM;
        }
        tree->objects = resized;
        tree->object_capacity = next_capacity;
    }
    tree->objects[tree->object_count++] = *object;
    tree->next_object_id++;
    *ref_out = object->ref;
    if (written_bytes_out != NULL)
    {
        *written_bytes_out = size;
    }
    return II42_OK;
}

static uint16_t
ii42_term_cow_path_slot(uint64_t leaf_index, uint16_t level)
{
    return (uint16_t) (
        (leaf_index >> ((uint32_t) level * II42_TERM_COW_RADIX_BITS)) &
        (II42_TERM_COW_RADIX_FANOUT - 1)
    );
}

static uint64_t
ii42_term_cow_path_prefix(uint64_t leaf_index, uint16_t level)
{
    return leaf_index >>
        ((uint32_t) (level + 1) * II42_TERM_COW_RADIX_BITS);
}

static const ii42_term_cow_child *
ii42_term_cow_node_child(
    const ii42_term_cow_node *node,
    uint16_t slot
)
{
    uint32_t left = 0;
    uint32_t right = node->child_count;

    while (left < right)
    {
        uint32_t middle = left + (right - left) / 2;

        if (node->children[middle].slot < slot)
        {
            left = middle + 1;
        }
        else
        {
            right = middle;
        }
    }
    if (left >= node->child_count ||
        node->children[left].slot != slot)
    {
        return NULL;
    }
    return &node->children[left];
}

static ii42_status
ii42_term_cow_node_set_child(
    ii42_term_cow_node *node,
    uint16_t slot,
    const ii42_term_cow_ref *ref
)
{
    uint32_t position = 0;

    if (node == NULL || !ii42_term_cow_ref_valid(ref) ||
        slot >= II42_TERM_COW_RADIX_FANOUT)
    {
        return II42_ERR_INVALID;
    }
    while (position < node->child_count &&
           node->children[position].slot < slot)
    {
        position++;
    }
    if (position < node->child_count &&
        node->children[position].slot == slot)
    {
        node->children[position].ref = *ref;
        return II42_OK;
    }
    if (node->child_count >= II42_TERM_COW_RADIX_FANOUT)
    {
        return II42_ERR_RANGE;
    }
    memmove(
        &node->children[position + 1],
        &node->children[position],
        (size_t) (node->child_count - position) *
            sizeof(*node->children)
    );
    memset(
        &node->children[position],
        0,
        sizeof(*node->children)
    );
    node->children[position].slot = slot;
    node->children[position].ref = *ref;
    node->child_count++;
    return II42_OK;
}

void
ii42_term_cow_tree_init(ii42_term_cow_tree *tree)
{
    if (tree != NULL)
    {
        memset(tree, 0, sizeof(*tree));
        tree->next_object_id = 1;
    }
}

void
ii42_term_cow_tree_free(ii42_term_cow_tree *tree)
{
    if (tree == NULL)
    {
        return;
    }
    free(tree->objects);
    memset(tree, 0, sizeof(*tree));
}

static ii42_status
ii42_term_cow_leaf_from_flat(
    uint32_t base_term_id,
    const ii42_term_directory *directory,
    const ii42_segment_manifest *manifest,
    ii42_term_cow_leaf *leaf_out,
    bool *nonempty_out
)
{
    ii42_term_cow_leaf leaf;
    bool nonempty = false;

    memset(&leaf, 0, sizeof(leaf));
    leaf.base_term_id = base_term_id;
    leaf.record_count = manifest->vocab_size - base_term_id;
    if (leaf.record_count > II42_TERM_COW_LEAF_TERMS)
    {
        leaf.record_count = II42_TERM_COW_LEAF_TERMS;
    }
    for (uint32_t record_index = 0;
         record_index < leaf.record_count;
         record_index++)
    {
        uint32_t term_id = base_term_id + record_index;
        uint64_t start = directory->term_offsets[term_id];
        uint64_t end = directory->term_offsets[term_id + 1];
        ii42_term_cow_record *record = &leaf.records[record_index];

        record->term_id = term_id;
        record->raw_document_frequency =
            manifest->doc_frequencies[term_id];
        record->extent_count = (uint32_t) (end - start);
        nonempty = nonempty ||
            record->raw_document_frequency != 0 ||
            record->extent_count != 0;
        for (uint32_t extent_index = 0;
             extent_index < record->extent_count;
             extent_index++)
        {
            const ii42_term_extent_descriptor *source =
                &directory->extents[start + extent_index];
            ii42_stable_term_extent *target =
                &record->extents[extent_index];

            target->segment_id =
                manifest->segments[source->segment_index].segment_id;
            target->kind = source->kind;
            target->posting_offset = source->posting_offset;
            target->posting_count = source->posting_count;
        }
        if (ii42_term_cow_record_validate(record) != II42_OK)
        {
            return II42_ERR_FORMAT;
        }
    }
    *leaf_out = leaf;
    *nonempty_out = nonempty;
    return II42_OK;
}

static ii42_status
ii42_term_cow_build_parent_level(
    ii42_term_cow_tree *tree,
    const ii42_term_cow_build_ref *children,
    size_t child_count,
    uint16_t level,
    ii42_term_cow_build_ref **parents_out,
    size_t *parent_count_out
)
{
    ii42_term_cow_build_ref *parents;
    size_t parent_count = 0;
    size_t child_index = 0;

    if (tree == NULL || parents_out == NULL ||
        parent_count_out == NULL || level >= II42_TERM_COW_RADIX_LEVELS ||
        (child_count > 0 && children == NULL))
    {
        return II42_ERR_INVALID;
    }
    parents = child_count > 0
        ? calloc(child_count, sizeof(*parents))
        : NULL;
    if (child_count > 0 && parents == NULL)
    {
        return II42_ERR_NOMEM;
    }
    while (child_index < child_count)
    {
        ii42_term_cow_object object;
        uint64_t parent_key =
            children[child_index].key >> II42_TERM_COW_RADIX_BITS;
        ii42_status status;

        memset(&object, 0, sizeof(object));
        object.ref.kind = II42_TERM_COW_OBJECT_NODE;
        object.value.node.level = level;
        object.value.node.prefix = parent_key;
        while (child_index < child_count &&
               (children[child_index].key >>
                II42_TERM_COW_RADIX_BITS) == parent_key)
        {
            uint16_t slot = (uint16_t) (
                children[child_index].key &
                (II42_TERM_COW_RADIX_FANOUT - 1)
            );

            status = ii42_term_cow_node_set_child(
                &object.value.node,
                slot,
                &children[child_index].ref
            );
            if (status != II42_OK)
            {
                free(parents);
                return status;
            }
            child_index++;
        }
        status = ii42_term_cow_tree_append_object(
            tree,
            &object,
            &parents[parent_count].ref,
            NULL
        );
        if (status != II42_OK)
        {
            free(parents);
            return status;
        }
        parents[parent_count].key = parent_key;
        parent_count++;
    }
    *parents_out = parents;
    *parent_count_out = parent_count;
    return II42_OK;
}

ii42_status
ii42_term_cow_tree_build(
    const ii42_term_directory *directory,
    const ii42_segment_manifest *manifest,
    ii42_term_cow_tree *tree_out
)
{
    ii42_term_cow_tree tree;
    ii42_term_cow_build_ref *current = NULL;
    size_t current_count = 0;
    size_t current_capacity = 0;
    ii42_status status;

    if (directory == NULL || manifest == NULL || tree_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_term_directory_validate(directory, manifest);
    if (status != II42_OK)
    {
        return status;
    }
    ii42_term_cow_tree_init(&tree);
    tree.vocab_size = manifest->vocab_size;

    for (uint32_t base_term_id = 0;
         base_term_id < manifest->vocab_size;
         base_term_id += II42_TERM_COW_LEAF_TERMS)
    {
        ii42_term_cow_object object;
        bool nonempty;

        memset(&object, 0, sizeof(object));
        object.ref.kind = II42_TERM_COW_OBJECT_LEAF;
        status = ii42_term_cow_leaf_from_flat(
            base_term_id,
            directory,
            manifest,
            &object.value.leaf,
            &nonempty
        );
        if (status != II42_OK)
        {
            goto fail;
        }
        if (!nonempty)
        {
            continue;
        }
        if (current_count == current_capacity)
        {
            size_t next_capacity = current_capacity == 0
                ? 16
                : current_capacity * 2;
            ii42_term_cow_build_ref *resized;

            if (next_capacity < current_capacity ||
                next_capacity > SIZE_MAX / sizeof(*current))
            {
                status = II42_ERR_RANGE;
                goto fail;
            }
            resized = realloc(
                current,
                next_capacity * sizeof(*current)
            );
            if (resized == NULL)
            {
                status = II42_ERR_NOMEM;
                goto fail;
            }
            current = resized;
            current_capacity = next_capacity;
        }
        status = ii42_term_cow_tree_append_object(
            &tree,
            &object,
            &current[current_count].ref,
            NULL
        );
        if (status != II42_OK)
        {
            goto fail;
        }
        current[current_count].key =
            base_term_id / II42_TERM_COW_LEAF_TERMS;
        current_count++;
    }

    for (uint16_t level = 0;
         level < II42_TERM_COW_RADIX_LEVELS;
         level++)
    {
        ii42_term_cow_build_ref *parents = NULL;
        size_t parent_count = 0;

        if (current_count == 0)
        {
            ii42_term_cow_object root;

            memset(&root, 0, sizeof(root));
            root.ref.kind = II42_TERM_COW_OBJECT_NODE;
            root.value.node.level =
                II42_TERM_COW_RADIX_LEVELS - 1;
            status = ii42_term_cow_tree_append_object(
                &tree,
                &root,
                &tree.root,
                NULL
            );
            if (status != II42_OK)
            {
                goto fail;
            }
            break;
        }
        status = ii42_term_cow_build_parent_level(
            &tree,
            current,
            current_count,
            level,
            &parents,
            &parent_count
        );
        free(current);
        current = parents;
        current_count = parent_count;
        current_capacity = parent_count;
        if (status != II42_OK)
        {
            goto fail;
        }
        if (level == II42_TERM_COW_RADIX_LEVELS - 1)
        {
            if (current_count != 1 || current[0].key != 0)
            {
                status = II42_ERR_FORMAT;
                goto fail;
            }
            tree.root = current[0].ref;
        }
    }
    free(current);
    status = ii42_term_cow_tree_validate(&tree);
    if (status != II42_OK)
    {
        ii42_term_cow_tree_free(&tree);
        return status;
    }
    ii42_term_cow_tree_free(tree_out);
    *tree_out = tree;
    return II42_OK;

fail:
    free(current);
    ii42_term_cow_tree_free(&tree);
    return status;
}

static ii42_status
ii42_term_cow_tree_validate_ref(
    const ii42_term_cow_tree *tree,
    const ii42_term_cow_ref *ref,
    uint16_t expected_level,
    uint64_t expected_prefix
)
{
    const ii42_term_cow_object *object =
        ii42_term_cow_tree_find_object(tree, ref);

    if (object == NULL ||
        ii42_term_cow_object_validate(object) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }
    if (expected_level < II42_TERM_COW_RADIX_LEVELS)
    {
        const ii42_term_cow_node *node;

        if (object->ref.kind != II42_TERM_COW_OBJECT_NODE)
        {
            return II42_ERR_FORMAT;
        }
        node = &object->value.node;
        if (node->level != expected_level ||
            node->prefix != expected_prefix)
        {
            return II42_ERR_FORMAT;
        }
        for (uint32_t child_index = 0;
             child_index < node->child_count;
             child_index++)
        {
            const ii42_term_cow_child *child =
                &node->children[child_index];
            uint64_t child_prefix =
                (expected_prefix << II42_TERM_COW_RADIX_BITS) |
                child->slot;
            ii42_status status;

            if (expected_level == 0)
            {
                const ii42_term_cow_object *leaf_object =
                    ii42_term_cow_tree_find_object(tree, &child->ref);
                uint64_t expected_base =
                    child_prefix * II42_TERM_COW_LEAF_TERMS;

                if (leaf_object == NULL ||
                    leaf_object->ref.kind !=
                        II42_TERM_COW_OBJECT_LEAF ||
                    ii42_term_cow_object_validate(leaf_object) !=
                        II42_OK ||
                    leaf_object->value.leaf.base_term_id !=
                        expected_base ||
                    expected_base >= tree->vocab_size)
                {
                    return II42_ERR_FORMAT;
                }
                continue;
            }
            status = ii42_term_cow_tree_validate_ref(
                tree,
                &child->ref,
                expected_level - 1,
                child_prefix
            );
            if (status != II42_OK)
            {
                return status;
            }
        }
    }
    return II42_OK;
}

ii42_status
ii42_term_cow_tree_validate(const ii42_term_cow_tree *tree)
{
    if (tree == NULL || tree->next_object_id == 0 ||
        tree->next_object_id != tree->object_count + 1 ||
        tree->root.kind != II42_TERM_COW_OBJECT_NODE)
    {
        return II42_ERR_FORMAT;
    }
    for (size_t object_index = 0;
         object_index < tree->object_count;
         object_index++)
    {
        const ii42_term_cow_object *object =
            &tree->objects[object_index];
        uint8_t *bytes = NULL;
        size_t size = 0;
        ii42_status status;

        if (object->ref.object_id != object_index + 1)
        {
            return II42_ERR_FORMAT;
        }
        status = ii42_term_cow_object_encode(object, &bytes, &size);
        if (status != II42_OK)
        {
            return status;
        }
        if (ii42_term_cow_checksum(bytes, size) !=
                object->ref.checksum ||
            ii42_segment_blob_checksum(bytes, size) !=
                object->ref.blob_checksum ||
            object->ref.object_bytes != size)
        {
            free(bytes);
            return II42_ERR_FORMAT;
        }
        free(bytes);
    }
    return ii42_term_cow_tree_validate_ref(
        tree,
        &tree->root,
        II42_TERM_COW_RADIX_LEVELS - 1,
        0
    );
}

static ii42_status
ii42_term_cow_tree_find_leaf(
    const ii42_term_cow_tree *tree,
    const ii42_term_cow_ref *root,
    uint64_t leaf_index,
    ii42_term_cow_ref *leaf_ref_out,
    const ii42_term_cow_leaf **leaf_out
)
{
    ii42_term_cow_ref current = *root;

    for (int level = II42_TERM_COW_RADIX_LEVELS - 1;
         level >= 0;
         level--)
    {
        const ii42_term_cow_object *object =
            ii42_term_cow_tree_find_object(tree, &current);
        const ii42_term_cow_child *child;

        if (object == NULL ||
            object->ref.kind != II42_TERM_COW_OBJECT_NODE ||
            object->value.node.level != (uint16_t) level ||
            object->value.node.prefix !=
                ii42_term_cow_path_prefix(
                    leaf_index,
                    (uint16_t) level))
        {
            return II42_ERR_FORMAT;
        }
        child = ii42_term_cow_node_child(
            &object->value.node,
            ii42_term_cow_path_slot(
                leaf_index,
                (uint16_t) level)
        );
        if (child == NULL)
        {
            *leaf_out = NULL;
            memset(leaf_ref_out, 0, sizeof(*leaf_ref_out));
            return II42_OK;
        }
        current = child->ref;
    }
    {
        const ii42_term_cow_object *object =
            ii42_term_cow_tree_find_object(tree, &current);

        if (object == NULL ||
            object->ref.kind != II42_TERM_COW_OBJECT_LEAF ||
            object->value.leaf.base_term_id !=
                leaf_index * II42_TERM_COW_LEAF_TERMS)
        {
            return II42_ERR_FORMAT;
        }
        *leaf_ref_out = current;
        *leaf_out = &object->value.leaf;
    }
    return II42_OK;
}

ii42_status
ii42_term_cow_tree_lookup_at(
    const ii42_term_cow_tree *tree,
    const ii42_term_cow_ref *root,
    uint32_t vocab_size,
    uint32_t term_id,
    ii42_term_cow_record *record_out
)
{
    const ii42_term_cow_leaf *leaf = NULL;
    ii42_term_cow_ref leaf_ref;
    uint64_t leaf_index;
    uint32_t record_index;
    ii42_status status;

    if (tree == NULL || root == NULL || record_out == NULL ||
        term_id >= vocab_size || vocab_size > tree->vocab_size)
    {
        return II42_ERR_INVALID;
    }
    leaf_index = term_id / II42_TERM_COW_LEAF_TERMS;
    record_index = term_id % II42_TERM_COW_LEAF_TERMS;
    status = ii42_term_cow_tree_find_leaf(
        tree,
        root,
        leaf_index,
        &leaf_ref,
        &leaf
    );
    if (status != II42_OK)
    {
        return status;
    }
    memset(record_out, 0, sizeof(*record_out));
    record_out->term_id = term_id;
    if (leaf == NULL || record_index >= leaf->record_count)
    {
        return II42_OK;
    }
    *record_out = leaf->records[record_index];
    return II42_OK;
}

ii42_status
ii42_term_cow_tree_lookup(
    const ii42_term_cow_tree *tree,
    uint32_t term_id,
    ii42_term_cow_record *record_out
)
{
    if (tree == NULL)
    {
        return II42_ERR_INVALID;
    }
    return ii42_term_cow_tree_lookup_at(
        tree,
        &tree->root,
        tree->vocab_size,
        term_id,
        record_out
    );
}

ii42_status
ii42_term_cow_lookup_external(
    const ii42_term_cow_ref *root,
    uint32_t vocab_size,
    uint32_t term_id,
    ii42_term_cow_object_loader loader,
    void *loader_context,
    ii42_term_cow_record *record_out
)
{
    ii42_term_cow_ref current;
    uint64_t leaf_index;
    uint32_t record_index;

    if (root == NULL || loader == NULL || record_out == NULL ||
        !ii42_term_cow_ref_valid(root) ||
        ii42_term_cow_ref_is_unbound(root) ||
        root->kind != II42_TERM_COW_OBJECT_NODE ||
        vocab_size == 0 || term_id >= vocab_size)
    {
        return II42_ERR_INVALID;
    }
    leaf_index = term_id / II42_TERM_COW_LEAF_TERMS;
    record_index = term_id % II42_TERM_COW_LEAF_TERMS;
    current = *root;

    for (int level = II42_TERM_COW_RADIX_LEVELS - 1;
         level >= 0;
         level--)
    {
        ii42_term_cow_object object;
        const ii42_term_cow_child *child;
        ii42_status status = loader(
            loader_context,
            &current,
            &object
        );

        if (status != II42_OK)
        {
            return status;
        }
        if (!ii42_term_cow_refs_equal(&object.ref, &current) ||
            ii42_term_cow_object_validate(&object) != II42_OK ||
            object.ref.kind != II42_TERM_COW_OBJECT_NODE ||
            object.value.node.level != (uint16_t) level ||
            object.value.node.prefix !=
                ii42_term_cow_path_prefix(
                    leaf_index,
                    (uint16_t) level))
        {
            return II42_ERR_FORMAT;
        }
        child = ii42_term_cow_node_child(
            &object.value.node,
            ii42_term_cow_path_slot(
                leaf_index,
                (uint16_t) level)
        );
        if (child == NULL)
        {
            memset(record_out, 0, sizeof(*record_out));
            record_out->term_id = term_id;
            return II42_OK;
        }
        if (ii42_term_cow_ref_is_unbound(&child->ref))
        {
            return II42_ERR_FORMAT;
        }
        current = child->ref;
    }

    {
        ii42_term_cow_object object;
        uint64_t expected_base =
            leaf_index * II42_TERM_COW_LEAF_TERMS;
        ii42_status status = loader(
            loader_context,
            &current,
            &object
        );

        if (status != II42_OK)
        {
            return status;
        }
        if (!ii42_term_cow_refs_equal(&object.ref, &current) ||
            ii42_term_cow_object_validate(&object) != II42_OK ||
            object.ref.kind != II42_TERM_COW_OBJECT_LEAF ||
            object.value.leaf.base_term_id != expected_base ||
            record_index >= object.value.leaf.record_count)
        {
            return II42_ERR_FORMAT;
        }
        *record_out = object.value.leaf.records[record_index];
    }
    return II42_OK;
}

static ii42_status
ii42_term_cow_tree_replace_leaf(
    ii42_term_cow_tree *tree,
    uint64_t leaf_index,
    const ii42_term_cow_ref *leaf_ref,
    ii42_term_cow_update_stats *stats
)
{
    ii42_term_cow_node path[II42_TERM_COW_RADIX_LEVELS];
    bool path_present[II42_TERM_COW_RADIX_LEVELS] = {false};
    ii42_term_cow_ref current = tree->root;
    ii42_term_cow_ref child_ref = *leaf_ref;
    ii42_status status;

    for (int level = II42_TERM_COW_RADIX_LEVELS - 1;
         level >= 0;
         level--)
    {
        const ii42_term_cow_object *object =
            ii42_term_cow_tree_find_object(tree, &current);
        const ii42_term_cow_child *child;

        if (object == NULL ||
            object->ref.kind != II42_TERM_COW_OBJECT_NODE ||
            object->value.node.level != (uint16_t) level)
        {
            return II42_ERR_FORMAT;
        }
        path[level] = object->value.node;
        path_present[level] = true;
        child = ii42_term_cow_node_child(
            &object->value.node,
            ii42_term_cow_path_slot(
                leaf_index,
                (uint16_t) level)
        );
        if (child == NULL)
        {
            break;
        }
        current = child->ref;
    }

    for (uint16_t level = 0;
         level < II42_TERM_COW_RADIX_LEVELS;
         level++)
    {
        ii42_term_cow_object object;
        size_t written_bytes = 0;

        memset(&object, 0, sizeof(object));
        object.ref.kind = II42_TERM_COW_OBJECT_NODE;
        if (path_present[level])
        {
            object.value.node = path[level];
        }
        else
        {
            object.value.node.level = level;
            object.value.node.prefix =
                ii42_term_cow_path_prefix(leaf_index, level);
        }
        status = ii42_term_cow_node_set_child(
            &object.value.node,
            ii42_term_cow_path_slot(leaf_index, level),
            &child_ref
        );
        if (status != II42_OK)
        {
            return status;
        }
        status = ii42_term_cow_tree_append_object(
            tree,
            &object,
            &child_ref,
            &written_bytes
        );
        if (status != II42_OK)
        {
            return status;
        }
        stats->written_nodes++;
        stats->written_bytes += written_bytes;
    }
    tree->root = child_ref;
    return II42_OK;
}

static ii42_status
ii42_term_cow_record_add_extent(
    ii42_term_cow_record *record,
    uint64_t segment_id,
    const ii42_segment_term_run *run
)
{
    ii42_stable_term_extent extent;
    uint32_t position = 0;

    if (record == NULL || segment_id == 0 || run == NULL ||
        record->extent_count >=
            II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM)
    {
        return II42_ERR_RANGE;
    }
    if (run->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL &&
        (run->posting_count > UINT32_MAX ||
         record->raw_document_frequency >
             UINT32_MAX - (uint32_t) run->posting_count))
    {
        return II42_ERR_RANGE;
    }
    memset(&extent, 0, sizeof(extent));
    extent.segment_id = segment_id;
    extent.kind = run->kind;
    extent.posting_offset = run->posting_offset;
    extent.posting_count = run->posting_count;
    while (position < record->extent_count &&
           (record->extents[position].segment_id < segment_id ||
            (record->extents[position].segment_id == segment_id &&
             record->extents[position].posting_offset <
                 run->posting_offset)))
    {
        position++;
    }
    if (position < record->extent_count &&
        record->extents[position].segment_id == segment_id &&
        record->extents[position].posting_offset ==
            run->posting_offset)
    {
        return II42_ERR_FORMAT;
    }
    memmove(
        &record->extents[position + 1],
        &record->extents[position],
        (size_t) (record->extent_count - position) *
            sizeof(*record->extents)
    );
    record->extents[position] = extent;
    record->extent_count++;
    if (run->kind == II42_POSTING_EXTENT_LEXICAL_NEUTRAL)
    {
        record->raw_document_frequency += (uint32_t) run->posting_count;
    }
    return ii42_term_cow_record_validate(record);
}

ii42_status
ii42_term_cow_tree_append_payload(
    ii42_term_cow_tree *tree,
    const ii42_segment_manifest *old_manifest,
    const ii42_segment_manifest *next_manifest,
    const ii42_segment_payload_view *new_payload,
    ii42_term_cow_update_stats *stats_out
)
{
    ii42_term_cow_update_stats stats = {0};
    size_t saved_object_count;
    uint64_t saved_next_object_id;
    ii42_term_cow_ref saved_root;
    uint32_t saved_vocab_size;
    uint32_t new_segment_index;
    uint32_t run_index = 0;
    ii42_status status;

    if (tree == NULL || old_manifest == NULL ||
        next_manifest == NULL || new_payload == NULL ||
        stats_out == NULL ||
        old_manifest->vocab_size != tree->vocab_size ||
        next_manifest->vocab_size < old_manifest->vocab_size ||
        next_manifest->segment_count != old_manifest->segment_count + 1)
    {
        return II42_ERR_INVALID;
    }
    status = ii42_segment_manifest_validate(old_manifest);
    if (status != II42_OK)
    {
        return status;
    }
    status = ii42_segment_manifest_validate(next_manifest);
    if (status != II42_OK)
    {
        return status;
    }
    for (new_segment_index = 0;
         new_segment_index < old_manifest->segment_count;
         new_segment_index++)
    {
        if (!ii42_segment_descriptor_equal(
                &old_manifest->segments[new_segment_index],
                &next_manifest->segments[new_segment_index]))
        {
            return II42_ERR_FORMAT;
        }
    }
    new_segment_index = old_manifest->segment_count;
    status = ii42_segment_posting_payload_validate(
        next_manifest,
        &next_manifest->segments[new_segment_index],
        new_payload
    );
    if (status != II42_OK)
    {
        return status;
    }

    saved_object_count = tree->object_count;
    saved_next_object_id = tree->next_object_id;
    saved_root = tree->root;
    saved_vocab_size = tree->vocab_size;
    tree->vocab_size = next_manifest->vocab_size;

    while (run_index < new_payload->run_count)
    {
        uint32_t first_run = run_index;
        uint32_t leaf_base =
            new_payload->runs[run_index].term_id /
            II42_TERM_COW_LEAF_TERMS *
            II42_TERM_COW_LEAF_TERMS;
        uint64_t leaf_index =
            leaf_base / II42_TERM_COW_LEAF_TERMS;
        const ii42_term_cow_leaf *old_leaf = NULL;
        ii42_term_cow_ref old_leaf_ref;
        ii42_term_cow_object leaf_object;
        ii42_term_cow_ref new_leaf_ref;
        size_t written_bytes = 0;

        status = ii42_term_cow_tree_find_leaf(
            tree,
            &tree->root,
            leaf_index,
            &old_leaf_ref,
            &old_leaf
        );
        if (status != II42_OK)
        {
            goto rollback;
        }
        memset(&leaf_object, 0, sizeof(leaf_object));
        leaf_object.ref.kind = II42_TERM_COW_OBJECT_LEAF;
        if (old_leaf != NULL)
        {
            leaf_object.value.leaf = *old_leaf;
        }
        else
        {
            leaf_object.value.leaf.base_term_id = leaf_base;
        }
        leaf_object.value.leaf.record_count =
            next_manifest->vocab_size - leaf_base;
        if (leaf_object.value.leaf.record_count >
            II42_TERM_COW_LEAF_TERMS)
        {
            leaf_object.value.leaf.record_count =
                II42_TERM_COW_LEAF_TERMS;
        }
        for (uint32_t record_index = 0;
             record_index < leaf_object.value.leaf.record_count;
             record_index++)
        {
            if (leaf_object.value.leaf.records[record_index].term_id == 0 &&
                leaf_base + record_index != 0)
            {
                leaf_object.value.leaf.records[record_index].term_id =
                    leaf_base + record_index;
            }
        }
        while (run_index < new_payload->run_count &&
               new_payload->runs[run_index].term_id <
                   leaf_base + II42_TERM_COW_LEAF_TERMS)
        {
            uint32_t term_id = new_payload->runs[run_index].term_id;
            ii42_term_cow_record *record =
                &leaf_object.value.leaf.records[term_id - leaf_base];

            if (term_id >= next_manifest->vocab_size)
            {
                status = II42_ERR_FORMAT;
                goto rollback;
            }
            if (run_index == first_run ||
                new_payload->runs[run_index - 1].term_id != term_id)
            {
                stats.changed_terms++;
            }
            status = ii42_term_cow_record_add_extent(
                record,
                next_manifest->segments[new_segment_index].segment_id,
                &new_payload->runs[run_index]
            );
            if (status != II42_OK)
            {
                goto rollback;
            }
            run_index++;
        }
        status = ii42_term_cow_tree_append_object(
            tree,
            &leaf_object,
            &new_leaf_ref,
            &written_bytes
        );
        if (status != II42_OK)
        {
            goto rollback;
        }
        stats.changed_leaves++;
        stats.written_leaves++;
        stats.written_bytes += written_bytes;
        status = ii42_term_cow_tree_replace_leaf(
            tree,
            leaf_index,
            &new_leaf_ref,
            &stats
        );
        if (status != II42_OK)
        {
            goto rollback;
        }
    }
    *stats_out = stats;
    return II42_OK;

rollback:
    tree->object_count = saved_object_count;
    tree->next_object_id = saved_next_object_id;
    tree->root = saved_root;
    tree->vocab_size = saved_vocab_size;
    memset(stats_out, 0, sizeof(*stats_out));
    return status;
}

static bool
ii42_term_cow_manifest_segment_index(
    const ii42_segment_manifest *manifest,
    uint64_t segment_id,
    uint32_t *segment_index_out
)
{
    for (uint32_t segment_index = 0;
         segment_index < manifest->segment_count;
         segment_index++)
    {
        if (manifest->segments[segment_index].segment_id == segment_id)
        {
            *segment_index_out = segment_index;
            return true;
        }
    }
    return false;
}

ii42_status
ii42_term_cow_tree_materialize_flat(
    const ii42_term_cow_tree *tree,
    const ii42_segment_manifest *manifest,
    ii42_term_directory *directory_out,
    uint32_t **doc_frequencies_out
)
{
    ii42_term_directory directory;
    uint32_t *doc_frequencies = NULL;
    uint64_t extent_count = 0;
    uint64_t extent_cursor = 0;
    ii42_status status;

    if (tree == NULL || manifest == NULL || directory_out == NULL ||
        doc_frequencies_out == NULL ||
        tree->vocab_size != manifest->vocab_size)
    {
        return II42_ERR_INVALID;
    }
    *doc_frequencies_out = NULL;
    ii42_term_directory_init(&directory);
    directory.vocab_size = tree->vocab_size;
    directory.term_offsets = calloc(
        (size_t) directory.vocab_size + 1,
        sizeof(*directory.term_offsets)
    );
    doc_frequencies = calloc(
        directory.vocab_size,
        sizeof(*doc_frequencies)
    );
    if (directory.term_offsets == NULL ||
        (directory.vocab_size > 0 && doc_frequencies == NULL))
    {
        free(doc_frequencies);
        ii42_term_directory_free(&directory);
        return II42_ERR_NOMEM;
    }
    for (uint32_t term_id = 0;
         term_id < directory.vocab_size;
         term_id++)
    {
        ii42_term_cow_record record;

        status = ii42_term_cow_tree_lookup(tree, term_id, &record);
        if (status != II42_OK ||
            extent_count > UINT32_MAX - record.extent_count)
        {
            free(doc_frequencies);
            ii42_term_directory_free(&directory);
            return status == II42_OK ? II42_ERR_RANGE : status;
        }
        directory.term_offsets[term_id] = extent_count;
        doc_frequencies[term_id] = record.raw_document_frequency;
        extent_count += record.extent_count;
    }
    directory.term_offsets[directory.vocab_size] = extent_count;
    directory.extent_count = (uint32_t) extent_count;
    if (directory.extent_count > 0)
    {
        directory.extents = calloc(
            directory.extent_count,
            sizeof(*directory.extents)
        );
        if (directory.extents == NULL)
        {
            free(doc_frequencies);
            ii42_term_directory_free(&directory);
            return II42_ERR_NOMEM;
        }
    }
    for (uint32_t term_id = 0;
         term_id < directory.vocab_size;
         term_id++)
    {
        ii42_term_cow_record record;

        status = ii42_term_cow_tree_lookup(tree, term_id, &record);
        if (status != II42_OK)
        {
            free(doc_frequencies);
            ii42_term_directory_free(&directory);
            return status;
        }
        for (uint32_t extent_index = 0;
             extent_index < record.extent_count;
             extent_index++)
        {
            const ii42_stable_term_extent *source =
                &record.extents[extent_index];
            ii42_term_extent_descriptor *target =
                &directory.extents[extent_cursor];
            uint32_t segment_index;

            if (!ii42_term_cow_manifest_segment_index(
                    manifest,
                    source->segment_id,
                    &segment_index))
            {
                free(doc_frequencies);
                ii42_term_directory_free(&directory);
                return II42_ERR_FORMAT;
            }
            target->segment_index = segment_index;
            target->kind = source->kind;
            target->posting_offset = source->posting_offset;
            target->posting_count = source->posting_count;
            extent_cursor++;
        }
    }
    if (extent_cursor != directory.extent_count)
    {
        free(doc_frequencies);
        ii42_term_directory_free(&directory);
        return II42_ERR_FORMAT;
    }
    status = ii42_term_directory_validate(&directory, manifest);
    if (status != II42_OK)
    {
        free(doc_frequencies);
        ii42_term_directory_free(&directory);
        return status;
    }
    ii42_term_directory_free(directory_out);
    *directory_out = directory;
    *doc_frequencies_out = doc_frequencies;
    return II42_OK;
}

ii42_status
ii42_term_cow_tree_object_serialize(
    const ii42_term_cow_tree *tree,
    const ii42_term_cow_ref *ref,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    const ii42_term_cow_object *object =
        ii42_term_cow_tree_find_object(tree, ref);

    if (object == NULL)
    {
        return II42_ERR_FORMAT;
    }
    return ii42_term_cow_object_encode(object, bytes_out, size_out);
}

ii42_status
ii42_term_cow_tree_prepare_object_for_storage(
    ii42_term_cow_tree *tree,
    uint64_t object_id,
    uint8_t **bytes_out,
    size_t *size_out
)
{
    ii42_term_cow_object *object;
    ii42_term_cow_object prepared;
    ii42_status status;

    if (tree == NULL || bytes_out == NULL || size_out == NULL ||
        object_id == 0 || object_id > tree->object_count)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    object = &tree->objects[object_id - 1];
    if (object->ref.object_id != object_id ||
        !ii42_term_cow_ref_is_unbound(&object->ref))
    {
        return II42_ERR_FORMAT;
    }
    prepared = *object;

    if (prepared.ref.kind == II42_TERM_COW_OBJECT_NODE)
    {
        ii42_term_cow_node *node = &prepared.value.node;

        for (uint32_t child_index = 0;
             child_index < node->child_count;
             child_index++)
        {
            ii42_term_cow_child *child =
                &node->children[child_index];
            ii42_term_cow_object *stored_child;

            if (child->ref.object_id == 0 ||
                child->ref.object_id >= object_id ||
                child->ref.object_id > tree->object_count)
            {
                return II42_ERR_FORMAT;
            }
            stored_child =
                &tree->objects[child->ref.object_id - 1];
            if (stored_child->ref.kind != child->ref.kind ||
                stored_child->ref.object_id != child->ref.object_id ||
                ii42_term_cow_ref_is_unbound(&stored_child->ref) ||
                !ii42_term_cow_ref_valid(&stored_child->ref))
            {
                return II42_ERR_FORMAT;
            }
            child->ref = stored_child->ref;
        }
    }
    status = ii42_term_cow_object_refresh_integrity(
        &prepared,
        bytes_out,
        size_out
    );
    if (status != II42_OK)
    {
        return status;
    }
    *object = prepared;
    return II42_OK;
}

ii42_status
ii42_term_cow_object_bind_storage(
    ii42_term_cow_object *object,
    const ii42_segment_object_ref *storage_ref
)
{
    ii42_term_cow_object bound;

    if (object == NULL || storage_ref == NULL ||
        !ii42_term_cow_ref_is_unbound(&object->ref) ||
        storage_ref->object_kind !=
            II42_SEGMENT_OBJECT_TERM_DIRECTORY ||
        storage_ref->object_id != object->ref.object_id ||
        storage_ref->object_bytes != object->ref.object_bytes ||
        storage_ref->object_checksum != object->ref.blob_checksum ||
        ii42_segment_object_ref_validate(
            storage_ref,
            UINT32_MAX) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }

    bound = *object;
    bound.ref.start_block = storage_ref->start_block;
    bound.ref.page_count = storage_ref->page_count;
    bound.ref.owner_manifest_id = storage_ref->owner_manifest_id;
    if (!ii42_term_cow_ref_valid(&bound.ref) ||
        ii42_term_cow_object_validate(&bound) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }
    *object = bound;
    return II42_OK;
}

ii42_status
ii42_term_cow_tree_bind_object_storage(
    ii42_term_cow_tree *tree,
    uint64_t object_id,
    const ii42_segment_object_ref *storage_ref
)
{
    ii42_term_cow_object *object;
    ii42_status status;

    if (tree == NULL || object_id == 0 ||
        object_id > tree->object_count)
    {
        return II42_ERR_INVALID;
    }
    object = &tree->objects[object_id - 1];
    status = ii42_term_cow_object_bind_storage(object, storage_ref);
    if (status != II42_OK)
    {
        return status;
    }
    if (tree->root.object_id == object_id)
    {
        tree->root = object->ref;
    }
    return II42_OK;
}

ii42_status
ii42_term_cow_ref_as_segment_object_ref(
    const ii42_term_cow_ref *ref,
    ii42_segment_object_ref *storage_ref_out
)
{
    ii42_segment_object_ref storage_ref;

    if (storage_ref_out == NULL ||
        !ii42_term_cow_ref_valid(ref) ||
        ii42_term_cow_ref_is_unbound(ref))
    {
        return II42_ERR_INVALID;
    }
    memset(&storage_ref, 0, sizeof(storage_ref));
    storage_ref.object_kind = II42_SEGMENT_OBJECT_TERM_DIRECTORY;
    storage_ref.start_block = ref->start_block;
    storage_ref.page_count = ref->page_count;
    storage_ref.object_id = ref->object_id;
    storage_ref.owner_manifest_id = ref->owner_manifest_id;
    storage_ref.object_bytes = ref->object_bytes;
    storage_ref.object_checksum = ref->blob_checksum;
    if (ii42_segment_object_ref_validate(
            &storage_ref,
            UINT32_MAX) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }
    *storage_ref_out = storage_ref;
    return II42_OK;
}

ii42_status
ii42_term_cow_object_deserialize(
    const uint8_t *bytes,
    size_t size,
    ii42_term_cow_object *object_out
)
{
    ii42_term_cow_object object;
    ii42_term_cow_object_kind kind;
    uint16_t level;
    uint32_t count;
    uint64_t key;
    size_t expected_size;

    if (bytes == NULL || object_out == NULL ||
        size < II42_TERM_COW_HEADER_SIZE ||
        ii42_term_cow_read_u32(bytes + 0) != II42_TERM_COW_MAGIC ||
        ii42_term_cow_read_u16(bytes + 4) != II42_TERM_COW_VERSION ||
        ii42_term_cow_read_u16(bytes + 6) !=
            II42_TERM_COW_HEADER_SIZE ||
        ii42_term_cow_read_u64(bytes + 32) != size)
    {
        return II42_ERR_FORMAT;
    }
    kind = (ii42_term_cow_object_kind)
        ii42_term_cow_read_u16(bytes + 8);
    level = ii42_term_cow_read_u16(bytes + 10);
    count = ii42_term_cow_read_u32(bytes + 12);
    key = ii42_term_cow_read_u64(bytes + 24);
    memset(&object, 0, sizeof(object));
    object.ref.kind = kind;
    object.ref.object_id = ii42_term_cow_read_u64(bytes + 16);
    object.ref.object_bytes = size;
    object.ref.checksum = ii42_term_cow_read_u64(
        bytes + II42_TERM_COW_CHECKSUM_OFFSET
    );
    object.ref.blob_checksum =
        ii42_segment_blob_checksum(bytes, size);
    if (object.ref.checksum == 0 ||
        object.ref.blob_checksum == 0 ||
        object.ref.checksum != ii42_term_cow_checksum(bytes, size))
    {
        return II42_ERR_FORMAT;
    }

    if (kind == II42_TERM_COW_OBJECT_NODE)
    {
        expected_size = II42_TERM_COW_HEADER_SIZE +
            (size_t) count * II42_TERM_COW_CHILD_SIZE;
        if (level >= II42_TERM_COW_RADIX_LEVELS ||
            count > II42_TERM_COW_RADIX_FANOUT ||
            expected_size != size)
        {
            return II42_ERR_FORMAT;
        }
        object.value.node.level = level;
        object.value.node.prefix = key;
        object.value.node.child_count = count;
        for (uint32_t child_index = 0;
             child_index < count;
             child_index++)
        {
            const uint8_t *child_bytes =
                bytes + II42_TERM_COW_HEADER_SIZE +
                (size_t) child_index * II42_TERM_COW_CHILD_SIZE;
            ii42_term_cow_child *child =
                &object.value.node.children[child_index];

            child->slot = ii42_term_cow_read_u16(child_bytes + 0);
            child->ref.kind = (ii42_term_cow_object_kind)
                ii42_term_cow_read_u16(child_bytes + 2);
            child->ref.start_block =
                ii42_term_cow_read_u32(child_bytes + 4);
            child->ref.page_count =
                ii42_term_cow_read_u32(child_bytes + 8);
            child->ref.reserved =
                ii42_term_cow_read_u32(child_bytes + 12);
            child->ref.object_id =
                ii42_term_cow_read_u64(child_bytes + 16);
            child->ref.owner_manifest_id =
                ii42_term_cow_read_u64(child_bytes + 24);
            child->ref.object_bytes =
                ii42_term_cow_read_u64(child_bytes + 32);
            child->ref.checksum =
                ii42_term_cow_read_u64(child_bytes + 40);
            child->ref.blob_checksum =
                ii42_term_cow_read_u64(child_bytes + 48);
        }
    }
    else if (kind == II42_TERM_COW_OBJECT_LEAF)
    {
        size_t records_offset = II42_TERM_COW_HEADER_SIZE;
        size_t extents_offset;

        if (level != 0 || key > UINT32_MAX ||
            count == 0 || count > II42_TERM_COW_LEAF_TERMS)
        {
            return II42_ERR_FORMAT;
        }
        expected_size = II42_TERM_COW_HEADER_SIZE +
            (size_t) count * II42_TERM_COW_RECORD_SIZE +
            (size_t) count *
                II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM *
                II42_TERM_COW_EXTENT_SIZE;
        if (expected_size != size)
        {
            return II42_ERR_FORMAT;
        }
        object.value.leaf.base_term_id = (uint32_t) key;
        object.value.leaf.record_count = count;
        extents_offset =
            records_offset + (size_t) count * II42_TERM_COW_RECORD_SIZE;
        for (uint32_t record_index = 0;
             record_index < count;
             record_index++)
        {
            const uint8_t *record_bytes =
                bytes + records_offset +
                (size_t) record_index * II42_TERM_COW_RECORD_SIZE;
            ii42_term_cow_record *record =
                &object.value.leaf.records[record_index];

            record->term_id =
                ii42_term_cow_read_u32(record_bytes + 0);
            record->raw_document_frequency =
                ii42_term_cow_read_u32(record_bytes + 4);
            record->flags =
                ii42_term_cow_read_u32(record_bytes + 8);
            record->extent_count =
                ii42_term_cow_read_u32(record_bytes + 12);
            record->neutral_fold_coverage =
                ii42_term_cow_read_u64(record_bytes + 16);
            record->impact_fold_coverage =
                ii42_term_cow_read_u64(record_bytes + 24);
            record->impact_statistics_epoch =
                ii42_term_cow_read_u64(record_bytes + 32);
            record->neutral_fold.object_id =
                ii42_term_cow_read_u64(record_bytes + 40);
            record->neutral_fold.checksum =
                ii42_term_cow_read_u64(record_bytes + 48);
            record->impact_fold.object_id =
                ii42_term_cow_read_u64(record_bytes + 56);
            record->impact_fold.checksum =
                ii42_term_cow_read_u64(record_bytes + 64);
            if (ii42_term_cow_read_u64(record_bytes + 72) != 0)
            {
                return II42_ERR_FORMAT;
            }
            for (uint32_t extent_index = 0;
                 extent_index <
                    II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM;
                 extent_index++)
            {
                const uint8_t *extent_bytes =
                    bytes + extents_offset +
                    ((size_t) record_index *
                         II42_TERM_DIRECTORY_MAX_EXTENTS_PER_TERM +
                     extent_index) * II42_TERM_COW_EXTENT_SIZE;
                ii42_stable_term_extent *extent =
                    &record->extents[extent_index];

                extent->segment_id =
                    ii42_term_cow_read_u64(extent_bytes + 0);
                extent->kind = (ii42_posting_extent_kind)
                    ii42_term_cow_read_u32(extent_bytes + 8);
                if (ii42_term_cow_read_u32(extent_bytes + 12) != 0)
                {
                    return II42_ERR_FORMAT;
                }
                extent->posting_offset =
                    ii42_term_cow_read_u64(extent_bytes + 16);
                extent->posting_count =
                    ii42_term_cow_read_u64(extent_bytes + 24);
            }
        }
    }
    else
    {
        return II42_ERR_FORMAT;
    }
    if (ii42_term_cow_object_validate(&object) != II42_OK)
    {
        return II42_ERR_FORMAT;
    }
    *object_out = object;
    return II42_OK;
}
