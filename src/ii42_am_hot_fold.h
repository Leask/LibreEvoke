#ifndef II42_AM_HOT_FOLD_H
#define II42_AM_HOT_FOLD_H

#include "postgres.h"

#define II42_AM_HOT_FOLD_MAGIC UINT32_C(0x46323449)
#define II42_AM_HOT_FOLD_VERSION UINT32_C(1)

/* Worker-published, exact-root read image for converged hot impact folds. */
typedef struct ii42_am_hot_fold_header
{
    uint32 magic;
    uint32 version;
    Size total_size;
    uint64 checksum;
    uint32 term_count;
    uint32 reserved;
    uint64 entry_count;
    Size terms_offset;
    Size entries_offset;
} ii42_am_hot_fold_header;

typedef struct ii42_am_hot_fold_term
{
    uint32 term_id;
    uint32 reserved;
    uint64 first_entry;
    uint64 entry_count;
} ii42_am_hot_fold_term;

typedef struct ii42_am_hot_fold_entry
{
    uint64 tie_break_key;
    uint32 document_slot;
    float score;
    ItemPointerData tid;
    uint16 reserved;
} ii42_am_hot_fold_entry;

#endif
