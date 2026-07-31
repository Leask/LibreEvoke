#ifndef II42_LEXICON_COW_H
#define II42_LEXICON_COW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ii42_core.h"

#define II42_LEXICON_COW_RADIX_BITS UINT32_C(6)
#define II42_LEXICON_COW_RADIX_FANOUT UINT32_C(64)
#define II42_LEXICON_COW_RADIX_LEVELS UINT32_C(11)
#define II42_LEXICON_COW_BUCKET_TARGET_BYTES UINT32_C(4096)

typedef enum ii42_lexicon_cow_object_kind
{
    II42_LEXICON_COW_OBJECT_INVALID = 0,
    II42_LEXICON_COW_OBJECT_NODE = 1,
    II42_LEXICON_COW_OBJECT_BUCKET = 2
} ii42_lexicon_cow_object_kind;

typedef struct ii42_lexicon_cow_ref
{
    ii42_lexicon_cow_object_kind kind;
    uint32_t reserved;
    uint64_t object_id;
    uint64_t owner_manifest_id;
    uint64_t object_bytes;
    uint64_t checksum;
} ii42_lexicon_cow_ref;

typedef struct ii42_lexicon_cow_key
{
    const uint8_t *bytes;
    uint32_t bytes_len;
    uint32_t term_id;
} ii42_lexicon_cow_key;

typedef struct ii42_lexicon_cow_entry
{
    uint8_t *bytes;
    uint32_t bytes_len;
    uint32_t term_id;
    uint64_t hash;
} ii42_lexicon_cow_entry;

typedef struct ii42_lexicon_cow_child
{
    uint16_t slot;
    uint16_t reserved;
    uint32_t term_count;
    ii42_lexicon_cow_ref ref;
} ii42_lexicon_cow_child;

typedef struct ii42_lexicon_cow_node
{
    uint16_t level;
    uint16_t reserved;
    uint32_t child_count;
    uint32_t term_count;
    uint32_t reserved2;
    uint64_t prefix;
    ii42_lexicon_cow_child children[II42_LEXICON_COW_RADIX_FANOUT];
} ii42_lexicon_cow_node;

typedef struct ii42_lexicon_cow_bucket
{
    uint16_t depth;
    uint16_t reserved;
    uint32_t entry_count;
    uint64_t prefix;
    ii42_lexicon_cow_entry *entries;
} ii42_lexicon_cow_bucket;

typedef struct ii42_lexicon_cow_object
{
    ii42_lexicon_cow_ref ref;
    union
    {
        ii42_lexicon_cow_node node;
        ii42_lexicon_cow_bucket bucket;
    } value;
} ii42_lexicon_cow_object;

typedef struct ii42_lexicon_cow_tree
{
    uint64_t hash_seed;
    uint32_t term_count;
    uint32_t reserved;
    uint64_t next_object_id;
    ii42_lexicon_cow_ref root;
    ii42_lexicon_cow_object *objects;
    size_t object_count;
    size_t object_capacity;
} ii42_lexicon_cow_tree;

typedef struct ii42_lexicon_cow_update_stats
{
    uint32_t changed_terms;
    uint32_t read_nodes;
    uint32_t read_buckets;
    uint32_t written_nodes;
    uint32_t written_buckets;
    uint64_t written_bytes;
} ii42_lexicon_cow_update_stats;

void ii42_lexicon_cow_tree_init(ii42_lexicon_cow_tree *tree);
void ii42_lexicon_cow_tree_free(ii42_lexicon_cow_tree *tree);
void ii42_lexicon_cow_object_free(ii42_lexicon_cow_object *object);

uint64_t ii42_lexicon_cow_hash(
    const uint8_t *bytes,
    size_t bytes_len,
    uint64_t seed
);

ii42_status ii42_lexicon_cow_tree_build(
    const ii42_lexicon_cow_key *keys,
    uint32_t key_count,
    uint64_t hash_seed,
    uint64_t owner_manifest_id,
    ii42_lexicon_cow_tree *tree_out
);

ii42_status ii42_lexicon_cow_tree_lookup(
    const ii42_lexicon_cow_tree *tree,
    const uint8_t *bytes,
    size_t bytes_len,
    uint32_t *term_id_out,
    bool *found_out
);

ii42_status ii42_lexicon_cow_tree_lookup_at(
    const ii42_lexicon_cow_tree *tree,
    const ii42_lexicon_cow_ref *root,
    const uint8_t *bytes,
    size_t bytes_len,
    uint32_t *term_id_out,
    bool *found_out
);

/*
 * Append a contiguous stable-id suffix by path-copying only buckets addressed
 * by the new keys and their shared radix ancestors. The saved old root remains
 * readable because every existing object is immutable.
 */
ii42_status ii42_lexicon_cow_tree_append(
    ii42_lexicon_cow_tree *tree,
    const ii42_lexicon_cow_ref *old_root,
    uint32_t old_term_count,
    const ii42_lexicon_cow_key *keys,
    uint32_t key_count,
    uint64_t owner_manifest_id,
    ii42_lexicon_cow_update_stats *stats_out
);

ii42_status ii42_lexicon_cow_tree_validate_at(
    const ii42_lexicon_cow_tree *tree,
    const ii42_lexicon_cow_ref *root,
    uint32_t expected_term_count
);

ii42_status ii42_lexicon_cow_tree_object_serialize(
    const ii42_lexicon_cow_tree *tree,
    const ii42_lexicon_cow_ref *ref,
    uint8_t **bytes_out,
    size_t *size_out
);

ii42_status ii42_lexicon_cow_object_deserialize(
    const uint8_t *bytes,
    size_t size,
    ii42_lexicon_cow_object *object_out
);

#endif
