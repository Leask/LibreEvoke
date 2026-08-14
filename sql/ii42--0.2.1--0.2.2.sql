-- ii42 0.2.1 -> 0.2.2
-- Keep routine product status bounded on relation-sized generations while
-- preserving an explicit owner-only deep storage audit.

CREATE OR REPLACE FUNCTION ii42_index_generation_status_internal(
    index_name regclass
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_generation_readiness_internal_c'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

CREATE OR REPLACE FUNCTION ii42_index_generation_audit_internal(
    index_name regclass
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_generation_audit_internal_c'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

COMMENT ON FUNCTION ii42_index_generation_status_internal(regclass) IS
$ii42_comment$
Read bounded generation metadata for the public product status path. This does
not perform complete COW closure, reachability, reclaim-marker, or semantic
accelerator directory audits.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_generation_audit_internal(regclass) IS
$ii42_comment$
Inspect the complete generation manifest owned by an ii42 index. This explicit
deep diagnostic validates COW closure, reachable objects, reclaim markers, and
semantic accelerator directory state; its cost is proportional to index size.
$ii42_comment$;

REVOKE EXECUTE ON FUNCTION ii42_index_generation_status_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_generation_audit_internal(regclass)
FROM PUBLIC;
