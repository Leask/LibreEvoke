#include "postgres.h"

#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "funcapi.h"
#include "libpq/pqformat.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/jsonb.h"
#include "utils/numeric.h"

#include "psql_bm25s_core.h"
#include "psql_bm25s_pg_common.h"
#include "psql_bm25s_storage.h"

PG_MODULE_MAGIC;

static void
psql_bm25s_builder_tokens_free(psql_bm25s_doc_tokens_builder *builder)
{
    size_t i;

    if (builder == NULL)
    {
        return;
    }

    for (i = 0; i < builder->len; i++)
    {
        size_t j;

        for (j = 0; j < builder->docs[i].len; j++)
        {
            if (builder->docs[i].tokens[j] != NULL)
            {
                pfree((void *) builder->docs[i].tokens[j]);
            }
        }
        if (builder->docs[i].tokens != NULL)
        {
            pfree((void *) builder->docs[i].tokens);
        }
    }
    if (builder->docs != NULL)
    {
        pfree(builder->docs);
    }
    memset(builder, 0, sizeof(*builder));
}

static void
psql_bm25s_builder_ids_free(psql_bm25s_doc_ids_builder *builder)
{
    size_t i;

    if (builder == NULL)
    {
        return;
    }

    for (i = 0; i < builder->len; i++)
    {
        if (builder->docs[i].token_ids != NULL)
        {
            pfree(builder->docs[i].token_ids);
        }
    }
    if (builder->docs != NULL)
    {
        pfree(builder->docs);
    }
    memset(builder, 0, sizeof(*builder));
}

static void
psql_bm25s_ensure_doc_tokens_capacity(
    psql_bm25s_doc_tokens_builder *builder
)
{
    if (builder->len == builder->capacity)
    {
        size_t new_capacity = builder->capacity == 0 ? 8 : builder->capacity * 2;

        if (builder->docs == NULL)
        {
            builder->docs = palloc(sizeof(*builder->docs) * new_capacity);
        }
        else
        {
            builder->docs = repalloc(
                builder->docs,
                sizeof(*builder->docs) * new_capacity
            );
        }
        builder->capacity = new_capacity;
    }
}

static void
psql_bm25s_ensure_doc_ids_capacity(
    psql_bm25s_doc_ids_builder *builder
)
{
    if (builder->len == builder->capacity)
    {
        size_t new_capacity = builder->capacity == 0 ? 8 : builder->capacity * 2;

        if (builder->docs == NULL)
        {
            builder->docs = palloc(sizeof(*builder->docs) * new_capacity);
        }
        else
        {
            builder->docs = repalloc(
                builder->docs,
                sizeof(*builder->docs) * new_capacity
            );
        }
        builder->capacity = new_capacity;
    }
}

static int32
psql_bm25s_jsonb_numeric_to_int32(const JsonbValue *value)
{
    Datum datum;

    if (value->type != jbvNumeric)
    {
        ereport(ERROR, (errmsg("expected integer token id in jsonb corpus")));
    }

    datum = DirectFunctionCall1(numeric_int4, NumericGetDatum(value->val.numeric));
    return DatumGetInt32(datum);
}

static void
psql_bm25s_parse_jsonb_token_corpus(
    Jsonb *jsonb,
    psql_bm25s_doc_tokens_builder *builder
)
{
    JsonbIterator *it;
    JsonbValue value;
    int token;

    memset(builder, 0, sizeof(*builder));
    it = JsonbIteratorInit(&jsonb->root);
    token = JsonbIteratorNext(&it, &value, false);
    if (token != WJB_BEGIN_ARRAY)
    {
        ereport(ERROR, (errmsg("token corpus must be a top-level jsonb array")));
    }

    while ((token = JsonbIteratorNext(&it, &value, false)) != WJB_END_ARRAY)
    {
        psql_bm25s_doc_tokens doc = {0};
        size_t doc_capacity = 0;

        if (token != WJB_BEGIN_ARRAY)
        {
            ereport(ERROR, (errmsg("token corpus must be an array of arrays")));
        }

        while ((token = JsonbIteratorNext(&it, &value, false)) != WJB_END_ARRAY)
        {
            char **tokens;

            if (token != WJB_ELEM || value.type != jbvString)
            {
                ereport(ERROR, (errmsg("token corpus inner arrays must contain strings")));
            }

            if (doc.len == doc_capacity)
            {
                doc_capacity = doc_capacity == 0 ? 8 : doc_capacity * 2;
                if (doc.tokens == NULL)
                {
                    tokens = palloc(sizeof(*doc.tokens) * doc_capacity);
                }
                else
                {
                    tokens = repalloc(
                        (void *) doc.tokens,
                        sizeof(*doc.tokens) * doc_capacity
                    );
                }
                doc.tokens = (const char **) tokens;
            }

            doc.tokens[doc.len] = pnstrdup(value.val.string.val, value.val.string.len);
            doc.len++;
        }

        psql_bm25s_ensure_doc_tokens_capacity(builder);
        builder->docs[builder->len++] = doc;
    }
}

static void
psql_bm25s_parse_jsonb_id_corpus(
    Jsonb *jsonb,
    psql_bm25s_doc_ids_builder *builder
)
{
    JsonbIterator *it;
    JsonbValue value;
    int token;

    memset(builder, 0, sizeof(*builder));
    it = JsonbIteratorInit(&jsonb->root);
    token = JsonbIteratorNext(&it, &value, false);
    if (token != WJB_BEGIN_ARRAY)
    {
        ereport(ERROR, (errmsg("id corpus must be a top-level jsonb array")));
    }

    while ((token = JsonbIteratorNext(&it, &value, false)) != WJB_END_ARRAY)
    {
        psql_bm25s_doc_ids doc = {0};
        size_t doc_capacity = 0;

        if (token != WJB_BEGIN_ARRAY)
        {
            ereport(ERROR, (errmsg("id corpus must be an array of arrays")));
        }

        while ((token = JsonbIteratorNext(&it, &value, false)) != WJB_END_ARRAY)
        {
            if (token != WJB_ELEM)
            {
                ereport(ERROR, (errmsg("id corpus inner arrays must contain integers")));
            }

            if (doc.len == doc_capacity)
            {
                doc_capacity = doc_capacity == 0 ? 8 : doc_capacity * 2;
                if (doc.token_ids == NULL)
                {
                    doc.token_ids = palloc(
                        sizeof(*doc.token_ids) * doc_capacity
                    );
                }
                else
                {
                    doc.token_ids = repalloc(
                        doc.token_ids,
                        sizeof(*doc.token_ids) * doc_capacity
                    );
                }
            }

            doc.token_ids[doc.len] = (uint32_t) psql_bm25s_jsonb_numeric_to_int32(&value);
            doc.len++;
        }

        psql_bm25s_ensure_doc_ids_capacity(builder);
        builder->docs[builder->len++] = doc;
    }
}

static psql_bm25s_params
psql_bm25s_pg_read_params(FunctionCallInfo fcinfo)
{
    psql_bm25s_params params;
    text *method_text;
    text *idf_method_text;
    char *method_cstr;
    char *idf_method_cstr;

    method_text = PG_GETARG_TEXT_PP(1);
    method_cstr = text_to_cstring(method_text);
    if (!psql_bm25s_parse_method(method_cstr, &params.method))
    {
        ereport(ERROR, (errmsg("invalid bm25 method: %s", method_cstr)));
    }
    pfree(method_cstr);

    if (PG_ARGISNULL(2))
    {
        params.idf_method = params.method;
    }
    else
    {
        idf_method_text = PG_GETARG_TEXT_PP(2);
        idf_method_cstr = text_to_cstring(idf_method_text);
        if (!psql_bm25s_parse_method(idf_method_cstr, &params.idf_method))
        {
            ereport(ERROR, (errmsg("invalid bm25 idf method: %s", idf_method_cstr)));
        }
        pfree(idf_method_cstr);
    }

    params.k1 = PG_GETARG_FLOAT4(3);
    params.b = PG_GETARG_FLOAT4(4);
    params.delta = PG_GETARG_FLOAT4(5);

    return params;
}

static ArrayType *
psql_bm25s_int4_array_from_result(const psql_bm25s_topk_result *result)
{
    Datum *values;
    size_t i;
    ArrayType *array;

    if (result->len == 0)
    {
        return construct_empty_array(INT4OID);
    }

    values = palloc(sizeof(*values) * result->len);
    for (i = 0; i < result->len; i++)
    {
        values[i] = Int32GetDatum((int32) result->doc_ids[i]);
    }
    array = construct_array(values, (int) result->len, INT4OID, 4, true, TYPALIGN_INT);
    pfree(values);
    return array;
}

static ArrayType *
psql_bm25s_float4_array_from_result(const psql_bm25s_topk_result *result)
{
    Datum *values;
    size_t i;
    ArrayType *array;

    if (result->len == 0)
    {
        return construct_empty_array(FLOAT4OID);
    }

    values = palloc(sizeof(*values) * result->len);
    for (i = 0; i < result->len; i++)
    {
        values[i] = Float4GetDatum(result->scores[i]);
    }
    array = construct_array(values, (int) result->len, FLOAT4OID, 4, true, TYPALIGN_INT);
    pfree(values);
    return array;
}

static Datum
psql_bm25s_make_topk_record(
    FunctionCallInfo fcinfo,
    const psql_bm25s_topk_result *result
)
{
    TupleDesc tupdesc;
    HeapTuple tuple;
    Datum values[2];
    bool nulls[2] = {false, false};

    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    BlessTupleDesc(tupdesc);
    values[0] = PointerGetDatum(psql_bm25s_int4_array_from_result(result));
    values[1] = PointerGetDatum(psql_bm25s_float4_array_from_result(result));
    tuple = heap_form_tuple(tupdesc, values, nulls);

    return HeapTupleGetDatum(tuple);
}

typedef struct psql_bm25s_pg_topk_ids_state
{
    psql_bm25s_index index;
    uint32_t *query_ids;
    float *weight_mask;
    float *scores;
    psql_bm25s_topk_result topk;
} psql_bm25s_pg_topk_ids_state;

typedef struct psql_bm25s_pg_topk_tokens_state
{
    psql_bm25s_index index;
    char **query_tokens;
    size_t query_len;
    const char **query_tokens_const;
    uint32_t *query_ids;
    float *weight_mask;
    float *scores;
    psql_bm25s_topk_result topk;
} psql_bm25s_pg_topk_tokens_state;

static void
psql_bm25s_pg_topk_ids_state_init(psql_bm25s_pg_topk_ids_state *state)
{
    memset(state, 0, sizeof(*state));
    psql_bm25s_index_init(&state->index);
}

static void
psql_bm25s_pg_topk_ids_state_cleanup(psql_bm25s_pg_topk_ids_state *state)
{
    psql_bm25s_topk_result_free(&state->topk);
    free(state->scores);
    if (state->weight_mask != NULL)
    {
        pfree(state->weight_mask);
    }
    if (state->query_ids != NULL)
    {
        pfree(state->query_ids);
    }
    psql_bm25s_index_free(&state->index);
    memset(state, 0, sizeof(*state));
}

static void
psql_bm25s_pg_topk_tokens_state_init(psql_bm25s_pg_topk_tokens_state *state)
{
    memset(state, 0, sizeof(*state));
    psql_bm25s_index_init(&state->index);
}

static void
psql_bm25s_pg_topk_tokens_state_cleanup(psql_bm25s_pg_topk_tokens_state *state)
{
    size_t i;

    psql_bm25s_topk_result_free(&state->topk);
    free(state->query_ids);
    free(state->scores);
    if (state->weight_mask != NULL)
    {
        pfree(state->weight_mask);
    }
    if (state->query_tokens != NULL)
    {
        for (i = 0; i < state->query_len; i++)
        {
            pfree(state->query_tokens[i]);
        }
        pfree(state->query_tokens);
    }
    if (state->query_tokens_const != NULL)
    {
        pfree((void *) state->query_tokens_const);
    }
    psql_bm25s_index_free(&state->index);
    memset(state, 0, sizeof(*state));
}

static bytea *
psql_bm25s_build_datum_from_index(const psql_bm25s_index *index)
{
    uint8_t *serialized = NULL;
    size_t serialized_len = 0;
    bytea *result;
    psql_bm25s_status status;

    status = psql_bm25s_serialize_index(index, &serialized, &serialized_len);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to serialize bm25 index: %s",
                               psql_bm25s_strerror(status))));
    }

    result = (bytea *) palloc(VARHDRSZ + serialized_len);
    SET_VARSIZE(result, VARHDRSZ + serialized_len);
    memcpy(VARDATA(result), serialized, serialized_len);
    free(serialized);
    return result;
}

static void
psql_bm25s_pg_load_index(bytea *datum, psql_bm25s_index *index_out)
{
    psql_bm25s_status status;

    status = psql_bm25s_deserialize_index(
        (const uint8_t *) VARDATA_ANY(datum),
        (size_t) VARSIZE_ANY_EXHDR(datum),
        index_out
    );
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to deserialize bm25 index: %s",
                               psql_bm25s_strerror(status))));
    }
}

static void
psql_bm25s_validate_serialized_bytes(
    const uint8_t *bytes,
    size_t len
)
{
    psql_bm25s_index index;
    psql_bm25s_status status;

    psql_bm25s_index_init(&index);
    status = psql_bm25s_deserialize_index(bytes, len, &index);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("invalid psql_bm25s_index value: %s",
                               psql_bm25s_strerror(status))));
    }
    psql_bm25s_index_free(&index);
}

PG_FUNCTION_INFO_V1(psql_bm25s_in);
Datum
psql_bm25s_in(PG_FUNCTION_ARGS)
{
    bytea *result;

    result = DatumGetByteaPP(
        DirectFunctionCall1(byteain, CStringGetDatum(PG_GETARG_CSTRING(0)))
    );

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA_ANY(result),
        (size_t) VARSIZE_ANY_EXHDR(result)
    );
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(psql_bm25s_out);
Datum
psql_bm25s_out(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw)
    );
    PG_RETURN_CSTRING(
        DatumGetCString(DirectFunctionCall1(byteaout, PG_GETARG_DATUM(0)))
    );
}

PG_FUNCTION_INFO_V1(psql_bm25s_describe);
Datum
psql_bm25s_describe(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    uint32_t num_docs;
    uint32_t vocab_size;
    uint64_t data_len;
    char *result;
    psql_bm25s_status status;

    status = psql_bm25s_peek_serialized_meta(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw),
        &num_docs,
        &vocab_size,
        &data_len
    );
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("invalid psql_bm25s_index value")));
    }

    result = psprintf(
        "psql_bm25s_index(docs=%u, vocab=%u, postings=%llu)",
        num_docs,
        vocab_size,
        (unsigned long long) data_len
    );
    PG_RETURN_TEXT_P(cstring_to_text(result));
}

PG_FUNCTION_INFO_V1(psql_bm25s_recv);
Datum
psql_bm25s_recv(PG_FUNCTION_ARGS)
{
    bytea *result;

    result = DatumGetByteaPP(DirectFunctionCall1(bytearecv, PG_GETARG_DATUM(0)));

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA_ANY(result),
        (size_t) VARSIZE_ANY_EXHDR(result)
    );
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(psql_bm25s_send);
Datum
psql_bm25s_send(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw)
    );
    PG_RETURN_BYTEA_P(DatumGetByteaPP(DirectFunctionCall1(
        byteasend,
        PG_GETARG_DATUM(0)
    )));
}

PG_FUNCTION_INFO_V1(psql_bm25s_to_bytea);
Datum
psql_bm25s_to_bytea(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    bytea *copy = (bytea *) palloc(VARSIZE_ANY(raw));

    memcpy(copy, raw, VARSIZE_ANY(raw));
    PG_RETURN_BYTEA_P(copy);
}

PG_FUNCTION_INFO_V1(psql_bm25s_from_bytea);
Datum
psql_bm25s_from_bytea(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    bytea *copy;

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw)
    );
    copy = (bytea *) palloc(VARSIZE_ANY(raw));
    memcpy(copy, raw, VARSIZE_ANY(raw));
    PG_RETURN_BYTEA_P(copy);
}

PG_FUNCTION_INFO_V1(psql_bm25s_build_ids);
Datum
psql_bm25s_build_ids(PG_FUNCTION_ARGS)
{
    Jsonb *corpus = PG_GETARG_JSONB_P(0);
    psql_bm25s_doc_ids_builder builder;
    psql_bm25s_params params;
    psql_bm25s_index index;
    psql_bm25s_status status;
    bytea *result = NULL;

    memset(&builder, 0, sizeof(builder));
    psql_bm25s_index_init(&index);

    PG_TRY();
    {
        params = psql_bm25s_pg_read_params(fcinfo);
        psql_bm25s_parse_jsonb_id_corpus(corpus, &builder);

        status = psql_bm25s_build_index_from_ids(
            builder.docs,
            builder.len,
            &params,
            PG_GETARG_BOOL(6),
            &index
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to build bm25 index: %s",
                                   psql_bm25s_strerror(status))));
        }

        result = psql_bm25s_build_datum_from_index(&index);
    }
    PG_CATCH();
    {
        psql_bm25s_builder_ids_free(&builder);
        psql_bm25s_index_free(&index);
        PG_RE_THROW();
    }
    PG_END_TRY();

    psql_bm25s_builder_ids_free(&builder);
    psql_bm25s_index_free(&index);
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(psql_bm25s_build_tokens);
Datum
psql_bm25s_build_tokens(PG_FUNCTION_ARGS)
{
    Jsonb *corpus = PG_GETARG_JSONB_P(0);
    psql_bm25s_doc_tokens_builder builder;
    psql_bm25s_params params;
    psql_bm25s_index index;
    psql_bm25s_status status;
    bytea *result = NULL;

    memset(&builder, 0, sizeof(builder));
    psql_bm25s_index_init(&index);

    PG_TRY();
    {
        params = psql_bm25s_pg_read_params(fcinfo);
        psql_bm25s_parse_jsonb_token_corpus(corpus, &builder);

        status = psql_bm25s_build_index_from_tokens(
            builder.docs,
            builder.len,
            &params,
            &index
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to build bm25 index: %s",
                                   psql_bm25s_strerror(status))));
        }

        result = psql_bm25s_build_datum_from_index(&index);
    }
    PG_CATCH();
    {
        psql_bm25s_builder_tokens_free(&builder);
        psql_bm25s_index_free(&index);
        PG_RE_THROW();
    }
    PG_END_TRY();

    psql_bm25s_builder_tokens_free(&builder);
    psql_bm25s_index_free(&index);
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(psql_bm25s_num_docs);
Datum
psql_bm25s_num_docs(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    uint32_t num_docs;
    uint32_t vocab_size;
    uint64_t data_len;
    psql_bm25s_status status;

    status = psql_bm25s_peek_serialized_meta(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw),
        &num_docs,
        &vocab_size,
        &data_len
    );
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("invalid psql_bm25s_index value")));
    }

    PG_RETURN_INT32((int32) num_docs);
}

PG_FUNCTION_INFO_V1(psql_bm25s_vocab_size);
Datum
psql_bm25s_vocab_size(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    uint32_t num_docs;
    uint32_t vocab_size;
    uint64_t data_len;
    psql_bm25s_status status;

    status = psql_bm25s_peek_serialized_meta(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw),
        &num_docs,
        &vocab_size,
        &data_len
    );
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("invalid psql_bm25s_index value")));
    }

    PG_RETURN_INT32((int32) vocab_size);
}

PG_FUNCTION_INFO_V1(psql_bm25s_topk_ids);
Datum
psql_bm25s_topk_ids(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
    int32 k = PG_GETARG_INT32(2);
    bool sorted = PG_GETARG_BOOL(3);
    ArrayType *weight_mask_array = PG_ARGISNULL(4) ? NULL : PG_GETARG_ARRAYTYPE_P(4);
    psql_bm25s_pg_topk_ids_state state;
    size_t query_len = 0;
    psql_bm25s_status status;
    Datum record = (Datum) 0;

    if (k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    psql_bm25s_pg_topk_ids_state_init(&state);

    PG_TRY();
    {
        psql_bm25s_pg_load_index(raw, &state.index);
        state.query_ids = psql_bm25s_array_read_query_ids(query_array, &query_len);
        state.weight_mask = psql_bm25s_array_read_weight_mask(
            weight_mask_array,
            state.index.num_docs
        );

        status = psql_bm25s_scores_from_ids(
            &state.index,
            state.query_ids,
            query_len,
            state.weight_mask,
            &state.scores
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to score query: %s",
                                   psql_bm25s_strerror(status))));
        }

        status = psql_bm25s_topk(
            state.scores,
            state.index.num_docs,
            (size_t) k,
            sorted,
            &state.topk
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to compute top-k: %s",
                                   psql_bm25s_strerror(status))));
        }

        record = psql_bm25s_make_topk_record(fcinfo, &state.topk);
    }
    PG_CATCH();
    {
        psql_bm25s_pg_topk_ids_state_cleanup(&state);
        PG_RE_THROW();
    }
    PG_END_TRY();

    psql_bm25s_pg_topk_ids_state_cleanup(&state);
    PG_RETURN_DATUM(record);
}

PG_FUNCTION_INFO_V1(psql_bm25s_topk_tokens);
Datum
psql_bm25s_topk_tokens(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
    int32 k = PG_GETARG_INT32(2);
    bool sorted = PG_GETARG_BOOL(3);
    ArrayType *weight_mask_array = PG_ARGISNULL(4) ? NULL : PG_GETARG_ARRAYTYPE_P(4);
    psql_bm25s_pg_topk_tokens_state state;
    size_t query_id_len;
    psql_bm25s_status status;
    size_t i;
    Datum record = (Datum) 0;

    if (k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    psql_bm25s_pg_topk_tokens_state_init(&state);

    PG_TRY();
    {
        psql_bm25s_pg_load_index(raw, &state.index);

        state.query_tokens = psql_bm25s_array_read_query_tokens(
            query_array,
            &state.query_len
        );
        state.query_tokens_const = palloc(
            sizeof(*state.query_tokens_const) * Max(state.query_len, 1)
        );
        for (i = 0; i < state.query_len; i++)
        {
            state.query_tokens_const[i] = state.query_tokens[i];
        }

        status = psql_bm25s_query_token_ids(
            &state.index,
            state.query_tokens_const,
            state.query_len,
            &state.query_ids,
            &query_id_len
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to map query tokens: %s",
                                   psql_bm25s_strerror(status))));
        }

        state.weight_mask = psql_bm25s_array_read_weight_mask(
            weight_mask_array,
            state.index.num_docs
        );
        status = psql_bm25s_scores_from_ids(
            &state.index,
            state.query_ids,
            query_id_len,
            state.weight_mask,
            &state.scores
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to score query: %s",
                                   psql_bm25s_strerror(status))));
        }

        status = psql_bm25s_topk(
            state.scores,
            state.index.num_docs,
            (size_t) k,
            sorted,
            &state.topk
        );
        if (status != PSQL_BM25S_OK)
        {
            ereport(ERROR, (errmsg("failed to compute top-k: %s",
                                   psql_bm25s_strerror(status))));
        }

        record = psql_bm25s_make_topk_record(fcinfo, &state.topk);
    }
    PG_CATCH();
    {
        psql_bm25s_pg_topk_tokens_state_cleanup(&state);
        PG_RE_THROW();
    }
    PG_END_TRY();

    psql_bm25s_pg_topk_tokens_state_cleanup(&state);
    PG_RETURN_DATUM(record);
}
