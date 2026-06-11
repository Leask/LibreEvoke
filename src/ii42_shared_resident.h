#ifndef II42_SHARED_RESIDENT_H
#define II42_SHARED_RESIDENT_H

#include "postgres.h"

#include "common/sha2.h"

typedef struct Ii42SharedResidentView
{
    const void *data;
    Size len;
    int slot;
    bool shared_resident;
} Ii42SharedResidentView;

extern bool ii42_shared_resident_available(void);

extern bool ii42_shared_resident_attach_generation(
    Oid generation_relation,
    const char *generation_id,
    const char *revision,
    uint8 payload_kind,
    Ii42SharedResidentView *view);

extern bool ii42_shared_resident_publish_generation(
    Oid generation_relation,
    const char *generation_id,
    const char *revision,
    uint8 payload_kind,
    const void *data,
    Size len);

extern bool ii42_shared_resident_retire_generation(
    Oid generation_relation,
    const char *generation_id,
    uint8 payload_kind,
    bool match_any_payload_kind);

extern void ii42_shared_resident_release(
    Ii42SharedResidentView *view);

#endif
