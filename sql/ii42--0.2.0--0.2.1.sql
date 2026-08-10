-- ii42 0.2.0 -> 0.2.1
-- Catalog-only reconciliation for the explicit runtime-precision contract.
-- Physical index generations and relation-owned postings are unchanged.

CREATE OR REPLACE FUNCTION ii42_runtime_service_query_atoms(
    model_path text,
    runtime_precision text,
    query_text text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_query_atoms'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_query_atoms(text, text, text) IS
'Encode text through the shared ii42 runtime with an explicit precision contract.';

CREATE OR REPLACE FUNCTION ii42_runtime_service_query_atoms_batch(
    model_path text,
    runtime_precision text,
    input_texts text[]
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_query_atoms_batch'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_query_atoms_batch(
    text, text, text[]
) IS
'Encode an explicit query batch through the shared runtime with an explicit precision contract.';

CREATE OR REPLACE FUNCTION ii42_runtime_service_document_atoms_batch(
    model_path text,
    runtime_precision text,
    input_texts text[]
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_document_atoms_batch'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_document_atoms_batch(
    text, text, text[]
) IS
'Encode an explicit document batch through the shared runtime with an explicit precision contract.';

CREATE OR REPLACE FUNCTION ii42_runtime_service_atoms_batch_internal(
    model_path text,
    runtime_precision text,
    request_mode text,
    input_texts text[]
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
BEGIN
    IF request_mode = 'document' THEN
        RETURN ii42_runtime_service_document_atoms_batch(
            model_path,
            runtime_precision,
            input_texts
        );
    ELSIF request_mode = 'query' THEN
        RETURN ii42_runtime_service_query_atoms_batch(
            model_path,
            runtime_precision,
            input_texts
        );
    END IF;

    RAISE EXCEPTION
        'unsupported ii42 runtime request mode: %',
        COALESCE(request_mode, '<null>')
        USING ERRCODE = 'invalid_parameter_value',
            HINT = 'Use request_mode=document or request_mode=query.';
END;
$$;

COMMENT ON FUNCTION ii42_runtime_service_atoms_batch_internal(
    text, text, text, text[]
) IS
'Internal shared batch encoder entrypoint with an explicit precision contract.';

CREATE OR REPLACE FUNCTION ii42_runtime_service_atoms_batch_internal(
    model_path text,
    request_mode text,
    input_texts text[]
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
BEGIN
    RETURN ii42_runtime_service_atoms_batch_internal(
        model_path,
        'fp16',
        request_mode,
        input_texts
    );
END;
$$;

COMMENT ON FUNCTION ii42_runtime_service_atoms_batch_internal(
    text, text, text[]
) IS
'Internal shared batch encoder entrypoint using the default fp16 precision.';

REVOKE EXECUTE ON FUNCTION ii42_runtime_service_query_atoms(
    text, text, text
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_query_atoms_batch(
    text, text, text[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_document_atoms_batch(
    text, text, text[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_atoms_batch_internal(
    text, text, text[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_atoms_batch_internal(
    text, text, text, text[]
) FROM PUBLIC;
