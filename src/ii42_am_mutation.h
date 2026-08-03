#ifndef II42_AM_MUTATION_H
#define II42_AM_MUTATION_H

#include "postgres.h"

#include "access/transam.h"

#include "ii42_document_cow.h"

#define II42_AM_ABORTED_DELTA_XID BootstrapTransactionId

typedef enum ii42_am_delta_xid_state
{
    II42_AM_DELTA_XID_COMMITTED = 0,
    II42_AM_DELTA_XID_ABORTED,
    II42_AM_DELTA_XID_UNRESOLVED
} ii42_am_delta_xid_state;

uint32 ii42_am_active_l0_rotation_record_limit(void);
bool ii42_am_delta_record_states(
    const TransactionId *record_xids,
    ii42_am_delta_xid_state *states_out,
    uint32 record_count
);
bool ii42_am_l0_expected_source_matches(
    uint8 record_kind,
    const ii42_document_cow_record *expected,
    const ii42_document_cow_record *current
);

#endif
