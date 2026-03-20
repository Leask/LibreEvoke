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
#include "psql_bm25s_storage.h"

PG_MODULE_MAGIC;

typedef struct psql_bm25s_doc_tokens_builder
{
    psql_bm25s_doc_tokens *docs;
    size_t len;
    size_t capacity;
} psql_bm25s_doc_tokens_builder;

typedef struct psql_bm25s_doc_ids_builder
{
    psql_bm25s_doc_ids *docs;
    size_t len;
    size_t capacity;
} psql_bm25s_doc_ids_builder;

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

static float *
psql_bm25s_pg_read_weight_mask(ArrayType *array, uint32_t expected_len)
{
    float *weights;
    Datum *datums;
    bool *nulls;
    int nelems;
    int i;

    if (array == NULL)
    {
        return NULL;
    }

    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("weight_mask must be a one-dimensional real[]")));
    }

    deconstruct_array(
        array,
        FLOAT4OID,
        4,
        true,
        TYPALIGN_INT,
        &datums,
        &nulls,
        &nelems
    );

    if (nelems != (int) expected_len)
    {
        ereport(ERROR, (errmsg("weight_mask length must equal number of indexed documents")));
    }

    weights = palloc(sizeof(*weights) * expected_len);
    for (i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("weight_mask cannot contain NULL elements")));
        }
        weights[i] = DatumGetFloat4(datums[i]);
    }

    if (datums != NULL)
    {
        pfree(datums);
    }
    if (nulls != NULL)
    {
        pfree(nulls);
    }
    return weights;
}

static uint32_t *
psql_bm25s_pg_read_query_ids(ArrayType *array, size_t *query_len_out)
{
    Datum *datums;
    bool *nulls;
    int nelems;
    int i;
    uint32_t *query_ids;

    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("query ids must be a one-dimensional int4[]")));
    }

    deconstruct_array(
        array,
        INT4OID,
        4,
        true,
        TYPALIGN_INT,
        &datums,
        &nulls,
        &nelems
    );

    query_ids = palloc(sizeof(*query_ids) * Max(nelems, 1));
    for (i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("query ids cannot contain NULL elements")));
        }
        query_ids[i] = (uint32_t) DatumGetInt32(datums[i]);
    }

    if (datums != NULL)
    {
        pfree(datums);
    }
    if (nulls != NULL)
    {
        pfree(nulls);
    }
    *query_len_out = (size_t) nelems;
    return query_ids;
}

static char **
psql_bm25s_pg_read_query_tokens(ArrayType *array, size_t *query_len_out)
{
    Datum *datums;
    bool *nulls;
    int nelems;
    int i;
    char **tokens;

    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("query tokens must be a one-dimensional text[]")));
    }

    deconstruct_array(
        array,
        TEXTOID,
        -1,
        false,
        TYPALIGN_INT,
        &datums,
        &nulls,
        &nelems
    );

    tokens = palloc(sizeof(*tokens) * Max(nelems, 1));
    for (i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("query tokens cannot contain NULL elements")));
        }
        tokens[i] = TextDatumGetCString(datums[i]);
    }

    if (datums != NULL)
    {
        pfree(datums);
    }
    if (nulls != NULL)
    {
        pfree(nulls);
    }
    *query_len_out = (size_t) nelems;
    return tokens;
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

static int
psql_bm25s_hex_nibble(char c)
{
    if (c >= '0' && c <= '9')
    {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f')
    {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F')
    {
        return 10 + (c - 'A');
    }
    return -1;
}

PG_FUNCTION_INFO_V1(psql_bm25s_in);
Datum
psql_bm25s_in(PG_FUNCTION_ARGS)
{
    const char *input = PG_GETARG_CSTRING(0);
    const char *ptr = input;
    size_t hex_len;
    size_t byte_len;
    bytea *result;
    size_t i;

    if (ptr[0] == '\\' && ptr[1] == 'x')
    {
        ptr += 2;
    }

    hex_len = strlen(ptr);
    if ((hex_len % 2) != 0)
    {
        ereport(ERROR, (errmsg("invalid psql_bm25s_index hex input")));
    }

    byte_len = hex_len / 2;
    result = (bytea *) palloc(VARHDRSZ + byte_len);
    SET_VARSIZE(result, VARHDRSZ + byte_len);

    for (i = 0; i < byte_len; i++)
    {
        int hi = psql_bm25s_hex_nibble(ptr[i * 2]);
        int lo = psql_bm25s_hex_nibble(ptr[i * 2 + 1]);

        if (hi < 0 || lo < 0)
        {
            ereport(ERROR, (errmsg("invalid psql_bm25s_index hex input")));
        }

        ((uint8_t *) VARDATA(result))[i] = (uint8_t) ((hi << 4) | lo);
    }

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA(result),
        (size_t) VARSIZE_ANY_EXHDR(result)
    );
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(psql_bm25s_out);
Datum
psql_bm25s_out(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    const uint8_t *bytes = (const uint8_t *) VARDATA_ANY(raw);
    size_t len = (size_t) VARSIZE_ANY_EXHDR(raw);
    char *result;
    static const char hex[] = "0123456789abcdef";
    size_t i;

    psql_bm25s_validate_serialized_bytes(bytes, len);

    result = palloc(len * 2 + 3);
    result[0] = '\\';
    result[1] = 'x';
    for (i = 0; i < len; i++)
    {
        result[2 + i * 2] = hex[bytes[i] >> 4];
        result[3 + i * 2] = hex[bytes[i] & 0x0F];
    }
    result[len * 2 + 2] = '\0';
    PG_RETURN_CSTRING(result);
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
    StringInfo buf = (StringInfo) PG_GETARG_POINTER(0);
    int len = buf->len - buf->cursor;
    bytea *result;

    if (len < 0)
    {
        ereport(ERROR, (errmsg("invalid psql_bm25s_index binary input")));
    }

    result = (bytea *) palloc(VARHDRSZ + (size_t) len);
    SET_VARSIZE(result, VARHDRSZ + (size_t) len);
    pq_copymsgbytes(buf, VARDATA(result), len);
    pq_getmsgend(buf);

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA(result),
        (size_t) VARSIZE_ANY_EXHDR(result)
    );
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(psql_bm25s_send);
Datum
psql_bm25s_send(PG_FUNCTION_ARGS)
{
    bytea *raw = PG_GETARG_BYTEA_PP(0);
    StringInfoData buf;

    psql_bm25s_validate_serialized_bytes(
        (const uint8_t *) VARDATA_ANY(raw),
        (size_t) VARSIZE_ANY_EXHDR(raw)
    );

    pq_begintypsend(&buf);
    pq_sendbytes(&buf, VARDATA_ANY(raw), VARSIZE_ANY_EXHDR(raw));
    PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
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
    bytea *result;

    params = psql_bm25s_pg_read_params(fcinfo);
    psql_bm25s_parse_jsonb_id_corpus(corpus, &builder);
    psql_bm25s_index_init(&index);

    status = psql_bm25s_build_index_from_ids(
        builder.docs,
        builder.len,
        &params,
        PG_GETARG_BOOL(6),
        &index
    );
    psql_bm25s_builder_ids_free(&builder);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to build bm25 index: %s",
                               psql_bm25s_strerror(status))));
    }

    result = psql_bm25s_build_datum_from_index(&index);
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
    bytea *result;

    params = psql_bm25s_pg_read_params(fcinfo);
    psql_bm25s_parse_jsonb_token_corpus(corpus, &builder);
    psql_bm25s_index_init(&index);

    status = psql_bm25s_build_index_from_tokens(
        builder.docs,
        builder.len,
        &params,
        &index
    );
    psql_bm25s_builder_tokens_free(&builder);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to build bm25 index: %s",
                               psql_bm25s_strerror(status))));
    }

    result = psql_bm25s_build_datum_from_index(&index);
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
    psql_bm25s_index index;
    uint32_t *query_ids;
    size_t query_len;
    float *weight_mask;
    float *scores = NULL;
    psql_bm25s_topk_result topk;
    psql_bm25s_status status;
    Datum record;

    if (k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    psql_bm25s_index_init(&index);
    memset(&topk, 0, sizeof(topk));
    psql_bm25s_pg_load_index(raw, &index);
    query_ids = psql_bm25s_pg_read_query_ids(query_array, &query_len);
    weight_mask = psql_bm25s_pg_read_weight_mask(weight_mask_array, index.num_docs);

    status = psql_bm25s_scores_from_ids(&index, query_ids, query_len, weight_mask, &scores);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to score query: %s",
                               psql_bm25s_strerror(status))));
    }

    status = psql_bm25s_topk(scores, index.num_docs, (size_t) k, sorted, &topk);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to compute top-k: %s",
                               psql_bm25s_strerror(status))));
    }

    record = psql_bm25s_make_topk_record(fcinfo, &topk);
    psql_bm25s_topk_result_free(&topk);
    free(scores);
    if (query_ids != NULL)
    {
        pfree(query_ids);
    }
    if (weight_mask != NULL)
    {
        pfree(weight_mask);
    }
    psql_bm25s_index_free(&index);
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
    psql_bm25s_index index;
    char **query_tokens;
    size_t query_len;
    const char **query_tokens_const;
    uint32_t *query_ids;
    size_t query_id_len;
    float *weight_mask;
    float *scores = NULL;
    psql_bm25s_topk_result topk;
    psql_bm25s_status status;
    size_t i;
    Datum record;

    if (k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    psql_bm25s_index_init(&index);
    memset(&topk, 0, sizeof(topk));
    psql_bm25s_pg_load_index(raw, &index);

    query_tokens = psql_bm25s_pg_read_query_tokens(query_array, &query_len);
    query_tokens_const = palloc(sizeof(*query_tokens_const) * Max(query_len, 1));
    for (i = 0; i < query_len; i++)
    {
        query_tokens_const[i] = query_tokens[i];
    }

    status = psql_bm25s_query_token_ids(
        &index,
        query_tokens_const,
        query_len,
        &query_ids,
        &query_id_len
    );
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to map query tokens: %s",
                               psql_bm25s_strerror(status))));
    }

    weight_mask = psql_bm25s_pg_read_weight_mask(weight_mask_array, index.num_docs);
    status = psql_bm25s_scores_from_ids(
        &index,
        query_ids,
        query_id_len,
        weight_mask,
        &scores
    );
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to score query: %s",
                               psql_bm25s_strerror(status))));
    }

    status = psql_bm25s_topk(scores, index.num_docs, (size_t) k, sorted, &topk);
    if (status != PSQL_BM25S_OK)
    {
        ereport(ERROR, (errmsg("failed to compute top-k: %s",
                               psql_bm25s_strerror(status))));
    }

    record = psql_bm25s_make_topk_record(fcinfo, &topk);
    psql_bm25s_topk_result_free(&topk);
    free(query_ids);
    free(scores);
    if (weight_mask != NULL)
    {
        pfree(weight_mask);
    }
    for (i = 0; i < query_len; i++)
    {
        pfree(query_tokens[i]);
    }
    pfree(query_tokens);
    pfree(query_tokens_const);
    psql_bm25s_index_free(&index);
    PG_RETURN_DATUM(record);
}
