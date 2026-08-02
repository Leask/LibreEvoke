#include "postgres.h"

#include "access/transam.h"
#include "access/xact.h"
#include "miscadmin.h"
#include "storage/lwlock.h"
#include "utils/acl.h"
#include "utils/builtins.h"
#include "utils/guc.h"

#include "ii42_am_mutation.h"

#define II42_AM_FROZEN_XID_AUDIT_SETTING \
    "ii42.test_require_frozen_delta_xids"
#define II42_AM_FROZEN_XID_AUDIT_DESCRIPTION "delta XID freeze audit"

static bool
ii42_am_frozen_xid_audit_enabled(void)
{
    const char *setting = GetConfigOptionByName(
        II42_AM_FROZEN_XID_AUDIT_SETTING,
        NULL,
        true
    );
    bool enabled = false;

    if (setting == NULL || setting[0] == '\0')
    {
        return false;
    }
    if (!parse_bool(setting, &enabled))
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "%s must be boolean",
                    II42_AM_FROZEN_XID_AUDIT_SETTING
                )
            )
        );
    }
    if (!enabled)
    {
        return false;
    }
    if (!superuser_arg(GetOuterUserId()))
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
                errmsg(
                    "%s failure injection is superuser-only",
                    II42_AM_FROZEN_XID_AUDIT_DESCRIPTION
                )
            )
        );
    }
    return true;
}

bool
ii42_am_delta_record_states(
    const TransactionId *record_xids,
    ii42_am_delta_xid_state *states_out,
    uint32 record_count
)
{
    volatile bool truncation_lock_held = false;
    bool has_normal_xid = false;

    if ((record_xids == NULL || states_out == NULL) &&
        record_count > 0)
    {
        ereport(ERROR, (errmsg("ii42 delta XID batch is invalid")));
    }
    for (uint32 i = 0; i < record_count; i++)
    {
        TransactionId record_xid = record_xids[i];

        if (TransactionIdIsNormal(record_xid) &&
            !TransactionIdIsCurrentTransactionId(record_xid))
        {
            has_normal_xid = true;
            break;
        }
    }
    if (has_normal_xid && ii42_am_frozen_xid_audit_enabled())
    {
        ereport(ERROR, (errmsg("ii42 delta record XID is not frozen")));
    }

    PG_TRY();
    {
        if (has_normal_xid)
        {
            LWLockAcquire(XactTruncationLock, LW_SHARED);
            truncation_lock_held = true;
        }
        for (uint32 i = 0; i < record_count; i++)
        {
            TransactionId record_xid = record_xids[i];

            if (record_xid == II42_AM_ABORTED_DELTA_XID)
            {
                states_out[i] = II42_AM_DELTA_XID_ABORTED;
            }
            else if (!TransactionIdIsValid(record_xid) ||
                     record_xid == FrozenTransactionId ||
                     !TransactionIdIsNormal(record_xid))
            {
                states_out[i] = II42_AM_DELTA_XID_COMMITTED;
            }
            else if (TransactionIdIsCurrentTransactionId(record_xid))
            {
                states_out[i] = II42_AM_DELTA_XID_UNRESOLVED;
            }
            else if (TransactionIdPrecedes(
                         record_xid,
                         TransamVariables->oldestClogXid) ||
                     TransactionIdDidCommit(record_xid))
            {
                states_out[i] = II42_AM_DELTA_XID_COMMITTED;
            }
            else if (TransactionIdDidAbort(record_xid))
            {
                states_out[i] = II42_AM_DELTA_XID_ABORTED;
            }
            else
            {
                states_out[i] = II42_AM_DELTA_XID_UNRESOLVED;
            }
        }
    }
    PG_FINALLY();
    {
        if (truncation_lock_held)
        {
            LWLockRelease(XactTruncationLock);
        }
    }
    PG_END_TRY();
    return has_normal_xid;
}
