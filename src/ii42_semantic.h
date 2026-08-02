#ifndef II42_SEMANTIC_H
#define II42_SEMANTIC_H

#include "postgres.h"

#define II42_CHECKOUT_SIGNATURE_HEX_LEN 64
#define II42_AM_SEMANTIC_SIGNATURE_LEN 32
#define II42_UNIFIED_DELTA_FINGERPRINT_BYTES 16
/*
 * The persisted checkout manifest still uses the ii42_model_v1 format label.
 * That label is data-format identity, not an internal or public SQL API.
 */

void ii42_checkout_signature(
    const char *model_path,
    char signature_out[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1]
);

void ii42_checkout_unified_contract(
    const char *model_path,
    uint32 *lexical_dims_out,
    uint32 *total_dims_out,
    float4 *semantic_budget_ratio_out
);

bool ii42_unified_delta_record_maybe_committed(TransactionId record_xid);
void ii42_unified_delta_records_maybe_committed(
    const TransactionId *record_xids,
    bool *committed_out,
    uint32 record_count
);
void ii42_unified_require_shared_runtime(void);
void ii42_unified_delta_append_lock(Oid index_oid);
void ii42_unified_delta_append_unlock(Oid index_oid);
bool ii42_unified_delta_current_xact_modified(Oid index_oid);
bool ii42_shared_preload_available(void);

#endif
