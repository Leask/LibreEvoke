#include "postgres.h"

#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "utils/array.h"
#include "utils/builtins.h"

static Oid
ii42_am_text_array_element_type(
    ArrayType *array,
    const char *context
)
{
    Oid element_type = ARR_ELEMTYPE(array);

    if (element_type != TEXTOID && element_type != VARCHAROID)
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "%s must use text[] or varchar[] values",
                    context
                )
            )
        );
    }

    return element_type;
}

static Datum
ii42_am_score_overlap_int4(ArrayType *doc_array, ArrayType *query_array)
{
    Datum *doc_datums = NULL;
    Datum *query_datums = NULL;
    bool *doc_nulls = NULL;
    bool *query_nulls = NULL;
    int doc_nelems = 0;
    int query_nelems = 0;
    int i;
    int overlap = 0;

    if (ARR_NDIM(doc_array) != 1 || ARR_NDIM(query_array) != 1)
    {
        ereport(
            ERROR,
            (
                errmsg("bm25 distance operator requires one-dimensional int4[] values")
            )
        );
    }

    deconstruct_array(
        doc_array,
        INT4OID,
        4,
        true,
        TYPALIGN_INT,
        &doc_datums,
        &doc_nulls,
        &doc_nelems
    );
    deconstruct_array(
        query_array,
        INT4OID,
        4,
        true,
        TYPALIGN_INT,
        &query_datums,
        &query_nulls,
        &query_nelems
    );

    for (i = 0; i < query_nelems; i++)
    {
        int j;

        if (query_nulls[i])
        {
            continue;
        }

        for (j = 0; j < doc_nelems; j++)
        {
            if (doc_nulls[j])
            {
                continue;
            }
            if (DatumGetInt32(doc_datums[j]) == DatumGetInt32(query_datums[i]))
            {
                overlap++;
                break;
            }
        }
    }

    if (doc_datums != NULL)
    {
        pfree(doc_datums);
    }
    if (doc_nulls != NULL)
    {
        pfree(doc_nulls);
    }
    if (query_datums != NULL)
    {
        pfree(query_datums);
    }
    if (query_nulls != NULL)
    {
        pfree(query_nulls);
    }

    return Float8GetDatum(-(double) overlap);
}

static Datum
ii42_am_score_overlap_text(ArrayType *doc_array, ArrayType *query_array)
{
    Datum *doc_datums = NULL;
    Datum *query_datums = NULL;
    bool *doc_nulls = NULL;
    bool *query_nulls = NULL;
    int doc_nelems = 0;
    int query_nelems = 0;
    int i;
    int overlap = 0;

    if (ARR_NDIM(doc_array) != 1 || ARR_NDIM(query_array) != 1)
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "bm25 distance operator requires one-dimensional text[] or varchar[] values"
                )
            )
        );
    }

    (void) ii42_am_text_array_element_type(
        doc_array,
        "bm25 distance operator"
    );
    (void) ii42_am_text_array_element_type(
        query_array,
        "bm25 distance operator"
    );
    deconstruct_array(
        doc_array,
        ARR_ELEMTYPE(doc_array),
        -1,
        false,
        TYPALIGN_INT,
        &doc_datums,
        &doc_nulls,
        &doc_nelems
    );
    deconstruct_array(
        query_array,
        ARR_ELEMTYPE(query_array),
        -1,
        false,
        TYPALIGN_INT,
        &query_datums,
        &query_nulls,
        &query_nelems
    );

    for (i = 0; i < query_nelems; i++)
    {
        int j;
        text *query_text;

        if (query_nulls[i])
        {
            continue;
        }

        query_text = DatumGetTextPP(query_datums[i]);
        for (j = 0; j < doc_nelems; j++)
        {
            text *doc_text;

            if (doc_nulls[j])
            {
                continue;
            }

            doc_text = DatumGetTextPP(doc_datums[j]);
            if (VARSIZE_ANY_EXHDR(doc_text) == VARSIZE_ANY_EXHDR(query_text) &&
                memcmp(
                    VARDATA_ANY(doc_text),
                    VARDATA_ANY(query_text),
                    VARSIZE_ANY_EXHDR(doc_text)
                ) == 0)
            {
                overlap++;
                break;
            }
        }
    }

    if (doc_datums != NULL)
    {
        pfree(doc_datums);
    }
    if (doc_nulls != NULL)
    {
        pfree(doc_nulls);
    }
    if (query_datums != NULL)
    {
        pfree(query_datums);
    }
    if (query_nulls != NULL)
    {
        pfree(query_nulls);
    }

    return Float8GetDatum(-(double) overlap);
}

PG_FUNCTION_INFO_V1(ii42_score_ids_op);
Datum
ii42_score_ids_op(PG_FUNCTION_ARGS)
{
    ArrayType *doc_array = PG_GETARG_ARRAYTYPE_P(0);
    ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);

    PG_RETURN_DATUM(ii42_am_score_overlap_int4(doc_array, query_array));
}

PG_FUNCTION_INFO_V1(ii42_score_tokens_op);
Datum
ii42_score_tokens_op(PG_FUNCTION_ARGS)
{
    ArrayType *doc_array = PG_GETARG_ARRAYTYPE_P(0);
    ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);

    PG_RETURN_DATUM(ii42_am_score_overlap_text(doc_array, query_array));
}
