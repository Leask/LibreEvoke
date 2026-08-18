#include "postgres.h"

#include "miscadmin.h"

#include "access/htup_details.h"
#include "catalog/namespace.h"
#include "executor/spi.h"
#include "storage/itemptr.h"
#include "utils/builtins.h"
#include "utils/jsonb.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/rel.h"

#include "ii42_filter.h"

#define II42_FILTER_MAX_PREDICATES 32
#define II42_FILTER_MAX_VALUES 4096
#define II42_FILTER_FETCH_ROWS 4096L

static char *
ii42_filter_json_key(const JsonbValue *value)
{
    if (value == NULL || value->type != jbvString ||
        value->val.string.len <= 0)
    {
        ereport(ERROR, (errmsg("ii42 filter keys must be non-empty strings")));
    }
    return pnstrdup(value->val.string.val, value->val.string.len);
}

static bool
ii42_filter_string_equals(const char *value, const char *expected)
{
    return value != NULL && expected != NULL &&
        strcmp(value, expected) == 0;
}

static uint64
ii42_filter_tid_key(const ItemPointerData *tid)
{
    return ((uint64) ItemPointerGetBlockNumber(tid) << 16) |
        (uint64) ItemPointerGetOffsetNumber(tid);
}

static int
ii42_filter_compare_tid_keys(const void *left, const void *right)
{
    uint64 left_key = *(const uint64 *) left;
    uint64 right_key = *(const uint64 *) right;

    if (left_key < right_key)
    {
        return -1;
    }
    if (left_key > right_key)
    {
        return 1;
    }
    return 0;
}

static void
ii42_filter_require_array(
    const JsonbValue *value,
    const char *column,
    const char *operation
)
{
    if (value == NULL || value->type != jbvBinary ||
        !JsonContainerIsArray(value->val.binary.data))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 filter for column %s", column),
                errdetail("Operation %s requires a JSON array.", operation)
            )
        );
    }
    if (JsonContainerSize(value->val.binary.data) > II42_FILTER_MAX_VALUES)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 filter for column %s", column),
                errdetail(
                    "Operation %s accepts at most %d values.",
                    operation,
                    II42_FILTER_MAX_VALUES
                )
            )
        );
    }
}

static void
ii42_filter_require_string(
    const JsonbValue *value,
    const char *column,
    const char *operation
)
{
    if (value == NULL || value->type != jbvString)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 filter for column %s", column),
                errdetail("Operation %s requires a JSON string.", operation)
            )
        );
    }
}

static void
ii42_filter_require_string_array(
    const JsonbValue *value,
    const char *column,
    const char *operation
)
{
    JsonbIterator *iterator;
    JsonbValue item;
    JsonbIteratorToken token;

    ii42_filter_require_array(value, column, operation);
    iterator = JsonbIteratorInit(value->val.binary.data);
    token = JsonbIteratorNext(&iterator, &item, true);
    if (token != WJB_BEGIN_ARRAY)
    {
        ereport(ERROR, (errmsg("invalid ii42 string filter array")));
    }
    while ((token = JsonbIteratorNext(&iterator, &item, true)) !=
           WJB_END_ARRAY)
    {
        if (token != WJB_ELEM || item.type != jbvString)
        {
            ereport(
                ERROR,
                (
                    errmsg("invalid ii42 filter for column %s", column),
                    errdetail(
                        "Operation %s requires an array of JSON strings.",
                        operation
                    )
                )
            );
        }
    }
}

static void
ii42_filter_require_range(
    const JsonbValue *value,
    const char *column
)
{
    JsonbIterator *iterator;
    JsonbValue item;
    JsonbIteratorToken token;
    int bound_count = 0;

    if (value == NULL || value->type != jbvBinary ||
        !JsonContainerIsObject(value->val.binary.data))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 filter for column %s", column),
                errdetail("Operation range requires a JSON object.")
            )
        );
    }
    iterator = JsonbIteratorInit(value->val.binary.data);
    token = JsonbIteratorNext(&iterator, &item, true);
    if (token != WJB_BEGIN_OBJECT)
    {
        ereport(ERROR, (errmsg("invalid ii42 range filter")));
    }
    while ((token = JsonbIteratorNext(&iterator, &item, true)) !=
           WJB_END_OBJECT)
    {
        char *bound;

        if (token != WJB_KEY)
        {
            ereport(ERROR, (errmsg("invalid ii42 range filter")));
        }
        bound = ii42_filter_json_key(&item);
        if (!ii42_filter_string_equals(bound, "gt") &&
            !ii42_filter_string_equals(bound, "gte") &&
            !ii42_filter_string_equals(bound, "lt") &&
            !ii42_filter_string_equals(bound, "lte"))
        {
            ereport(
                ERROR,
                (
                    errmsg("invalid ii42 range bound %s", bound),
                    errhint("Use gt, gte, lt, or lte.")
                )
            );
        }
        pfree(bound);
        token = JsonbIteratorNext(&iterator, &item, true);
        if (token != WJB_VALUE || item.type == jbvNull ||
            item.type == jbvBinary)
        {
            ereport(
                ERROR,
                (
                    errmsg("invalid ii42 range filter for column %s", column),
                    errdetail("Range bounds must be non-null scalar values.")
                )
            );
        }
        bound_count++;
    }
    if (bound_count == 0)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 range filter for column %s", column),
                errdetail("At least one range bound is required.")
            )
        );
    }
}

static void
ii42_filter_append_typed_value(
    StringInfo query,
    const char *qualified_relation,
    const char *quoted_column,
    const char *column_literal,
    const char *json_expression
)
{
    appendStringInfo(
        query,
        "(jsonb_populate_record(NULL::%s, "
        "jsonb_build_object(%s, %s))).%s",
        qualified_relation,
        column_literal,
        json_expression,
        quoted_column
    );
}

static void
ii42_filter_append_range(
    StringInfo query,
    const char *qualified_relation,
    const char *quoted_column,
    const char *column_literal,
    JsonbContainer *range
)
{
    JsonbIterator *iterator = JsonbIteratorInit(range);
    JsonbValue item;
    JsonbIteratorToken token;
    bool first = true;

    token = JsonbIteratorNext(&iterator, &item, true);
    if (token != WJB_BEGIN_OBJECT)
    {
        ereport(ERROR, (errmsg("invalid ii42 range filter")));
    }
    while ((token = JsonbIteratorNext(&iterator, &item, true)) !=
           WJB_END_OBJECT)
    {
        char *bound = ii42_filter_json_key(&item);
        const char *sql_operator;
        char *bound_literal;
        char *json_expression;

        token = JsonbIteratorNext(&iterator, &item, true);
        if (token != WJB_VALUE)
        {
            ereport(ERROR, (errmsg("invalid ii42 range filter")));
        }
        if (ii42_filter_string_equals(bound, "gt"))
        {
            sql_operator = ">";
        }
        else if (ii42_filter_string_equals(bound, "gte"))
        {
            sql_operator = ">=";
        }
        else if (ii42_filter_string_equals(bound, "lt"))
        {
            sql_operator = "<";
        }
        else
        {
            sql_operator = "<=";
        }
        if (!first)
        {
            appendStringInfoString(query, " AND ");
        }
        first = false;
        appendStringInfo(query, "source.%s %s ", quoted_column, sql_operator);
        bound_literal = quote_literal_cstr(bound);
        json_expression = psprintf(
            "$1 -> %s -> 'range' -> %s",
            column_literal,
            bound_literal
        );
        ii42_filter_append_typed_value(
            query,
            qualified_relation,
            quoted_column,
            column_literal,
            json_expression
        );
        pfree(json_expression);
        pfree(bound_literal);
        pfree(bound);
    }
}

static void
ii42_filter_append_predicate(
    StringInfo query,
    Relation heap_relation,
    const char *qualified_relation,
    const char *column,
    const char *operation,
    const JsonbValue *operand
)
{
    AttrNumber attribute_number;
    Form_pg_attribute attribute;
    Oid element_type = InvalidOid;
    char type_category = TYPCATEGORY_INVALID;
    bool type_preferred = false;
    bool string_array = false;
    const char *quoted_column;
    char *column_literal;
    char *operation_literal;
    char *json_expression;

    attribute_number = get_attnum(RelationGetRelid(heap_relation), column);
    if (attribute_number <= 0)
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 filter column %s does not exist", column),
                errdetail(
                    "Filters may reference ordinary columns of relation %s.",
                    RelationGetRelationName(heap_relation)
                )
            )
        );
    }
    attribute = TupleDescAttr(
        RelationGetDescr(heap_relation),
        attribute_number - 1
    );
    if (attribute->attisdropped)
    {
        ereport(ERROR, (errmsg("ii42 filter column %s was dropped", column)));
    }
    element_type = get_element_type(attribute->atttypid);
    if (ii42_filter_string_equals(operation, "overlap") &&
        element_type == InvalidOid)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 overlap filter for column %s", column),
                errdetail("The source column must have an array type.")
            )
        );
    }
    if (ii42_filter_string_equals(operation, "ilike") ||
        ii42_filter_string_equals(operation, "ilike_any"))
    {
        Oid comparison_type = element_type == InvalidOid
            ? attribute->atttypid
            : element_type;

        get_type_category_preferred(
            getBaseType(comparison_type),
            &type_category,
            &type_preferred
        );
        if (type_category != TYPCATEGORY_STRING)
        {
            ereport(
                ERROR,
                (
                    errmsg("invalid ii42 text filter for column %s", column),
                    errdetail("The source column must have a string type.")
                )
            );
        }
        string_array = element_type != InvalidOid;
    }

    quoted_column = quote_identifier(column);
    column_literal = quote_literal_cstr(column);
    operation_literal = quote_literal_cstr(operation);
    json_expression = psprintf(
        "$1 -> %s -> %s",
        column_literal,
        operation_literal
    );

    if (ii42_filter_string_equals(operation, "eq"))
    {
        if (operand->type == jbvNull)
        {
            appendStringInfo(query, "source.%s IS NULL", quoted_column);
        }
        else
        {
            appendStringInfo(query, "source.%s = ", quoted_column);
            ii42_filter_append_typed_value(
                query,
                qualified_relation,
                quoted_column,
                column_literal,
                json_expression
            );
        }
    }
    else if (ii42_filter_string_equals(operation, "in"))
    {
        ii42_filter_require_array(operand, column, operation);
        if (JsonContainerSize(operand->val.binary.data) == 0)
        {
            appendStringInfoString(query, "FALSE");
        }
        else
        {
            appendStringInfo(query, "source.%s = ANY (ARRAY(", quoted_column);
            appendStringInfo(
                query,
                "SELECT (jsonb_populate_record(NULL::%s, "
                "jsonb_build_object(%s, item.value))).%s "
                "FROM jsonb_array_elements(%s) AS item(value)",
                qualified_relation,
                column_literal,
                quoted_column,
                json_expression
            );
            appendStringInfoString(query, "))");
        }
    }
    else if (ii42_filter_string_equals(operation, "overlap"))
    {
        ii42_filter_require_array(operand, column, operation);
        if (JsonContainerSize(operand->val.binary.data) == 0)
        {
            appendStringInfoString(query, "FALSE");
        }
        else
        {
            appendStringInfo(query, "source.%s && ", quoted_column);
            ii42_filter_append_typed_value(
                query,
                qualified_relation,
                quoted_column,
                column_literal,
                json_expression
            );
        }
    }
    else if (ii42_filter_string_equals(operation, "ilike"))
    {
        ii42_filter_require_string(operand, column, operation);
        if (string_array)
        {
            appendStringInfo(
                query,
                "EXISTS (SELECT 1 FROM unnest(source.%s) AS "
                "source_item(value) WHERE source_item.value::text ILIKE "
                "(%s #>> '{}'))",
                quoted_column,
                json_expression
            );
        }
        else
        {
            appendStringInfo(query, "source.%s ILIKE ", quoted_column);
            ii42_filter_append_typed_value(
                query,
                qualified_relation,
                quoted_column,
                column_literal,
                json_expression
            );
        }
    }
    else if (ii42_filter_string_equals(operation, "ilike_any"))
    {
        ii42_filter_require_string_array(operand, column, operation);
        if (JsonContainerSize(operand->val.binary.data) == 0)
        {
            appendStringInfoString(query, "FALSE");
        }
        else
        {
            if (string_array)
            {
                appendStringInfo(
                    query,
                    "EXISTS (SELECT 1 FROM unnest(source.%s) AS "
                    "source_item(value) WHERE source_item.value::text "
                    "ILIKE ANY (ARRAY(SELECT item.value #>> '{}' FROM "
                    "jsonb_array_elements(%s) AS item(value))))",
                    quoted_column,
                    json_expression
                );
            }
            else
            {
                appendStringInfo(
                    query,
                    "source.%s ILIKE ANY (ARRAY(",
                    quoted_column
                );
                appendStringInfo(
                    query,
                    "SELECT (jsonb_populate_record(NULL::%s, "
                    "jsonb_build_object(%s, item.value))).%s "
                    "FROM jsonb_array_elements(%s) AS item(value)",
                    qualified_relation,
                    column_literal,
                    quoted_column,
                    json_expression
                );
                appendStringInfoString(query, "))");
            }
        }
    }
    else
    {
        ii42_filter_require_range(operand, column);
        appendStringInfoChar(query, '(');
        ii42_filter_append_range(
            query,
            qualified_relation,
            quoted_column,
            column_literal,
            operand->val.binary.data
        );
        appendStringInfoChar(query, ')');
    }

    pfree(json_expression);
    pfree(operation_literal);
    pfree(column_literal);
}

static char *
ii42_filter_build_query(Relation heap_relation, Jsonb *filters)
{
    JsonbIterator *iterator;
    JsonbValue item;
    JsonbIteratorToken token;
    StringInfoData query;
    char *namespace_name;
    char *qualified_relation;
    int predicate_count = 0;

    if (filters == NULL || !JB_ROOT_IS_OBJECT(filters) ||
        JB_ROOT_COUNT(filters) == 0)
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 filters must be a non-empty JSON object"),
                errhint(
                    "Use {\"column\": {\"eq\": value}} or call "
                    "ii42_search without filters."
                )
            )
        );
    }
    if (JB_ROOT_COUNT(filters) > II42_FILTER_MAX_PREDICATES)
    {
        ereport(
            ERROR,
            (
                errmsg("too many ii42 filter predicates"),
                errdetail(
                    "At most %d predicates are supported.",
                    II42_FILTER_MAX_PREDICATES
                )
            )
        );
    }

    namespace_name = get_namespace_name(RelationGetNamespace(heap_relation));
    qualified_relation = quote_qualified_identifier(
        namespace_name,
        RelationGetRelationName(heap_relation)
    );
    initStringInfo(&query);
    appendStringInfo(
        &query,
        "SELECT source.ctid FROM ONLY %s AS source WHERE ",
        qualified_relation
    );

    iterator = JsonbIteratorInit(&filters->root);
    token = JsonbIteratorNext(&iterator, &item, true);
    if (token != WJB_BEGIN_OBJECT)
    {
        ereport(ERROR, (errmsg("invalid ii42 filter object")));
    }
    while ((token = JsonbIteratorNext(&iterator, &item, true)) !=
           WJB_END_OBJECT)
    {
        JsonbValue predicate;
        JsonbIterator *predicate_iterator;
        JsonbIteratorToken predicate_token;
        JsonbValue operation_value;
        JsonbValue operand;
        char *column;
        char *operation;

        if (token != WJB_KEY)
        {
            ereport(ERROR, (errmsg("invalid ii42 filter object")));
        }
        column = ii42_filter_json_key(&item);
        token = JsonbIteratorNext(&iterator, &predicate, true);
        if (token != WJB_VALUE || predicate.type != jbvBinary ||
            !JsonContainerIsObject(predicate.val.binary.data) ||
            JsonContainerSize(predicate.val.binary.data) != 1)
        {
            ereport(
                ERROR,
                (
                    errmsg("invalid ii42 filter for column %s", column),
                    errdetail("Each column must specify exactly one operation.")
                )
            );
        }
        predicate_iterator = JsonbIteratorInit(predicate.val.binary.data);
        predicate_token = JsonbIteratorNext(
            &predicate_iterator,
            &operation_value,
            true
        );
        if (predicate_token != WJB_BEGIN_OBJECT ||
            JsonbIteratorNext(
                &predicate_iterator,
                &operation_value,
                true
            ) != WJB_KEY)
        {
            ereport(ERROR, (errmsg("invalid ii42 filter predicate")));
        }
        operation = ii42_filter_json_key(&operation_value);
        predicate_token = JsonbIteratorNext(
            &predicate_iterator,
            &operand,
            true
        );
        if (predicate_token != WJB_VALUE ||
            (!ii42_filter_string_equals(operation, "eq") &&
             !ii42_filter_string_equals(operation, "in") &&
             !ii42_filter_string_equals(operation, "overlap") &&
             !ii42_filter_string_equals(operation, "ilike") &&
             !ii42_filter_string_equals(operation, "ilike_any") &&
             !ii42_filter_string_equals(operation, "range")))
        {
            ereport(
                ERROR,
                (
                    errmsg("unsupported ii42 filter operation %s", operation),
                    errhint(
                        "Use eq, in, overlap, ilike, ilike_any, or range."
                    )
                )
            );
        }
        if (predicate_count > 0)
        {
            appendStringInfoString(&query, " AND ");
        }
        ii42_filter_append_predicate(
            &query,
            heap_relation,
            qualified_relation,
            column,
            operation,
            &operand
        );
        predicate_count++;
        pfree(operation);
        pfree(column);
    }
    pfree(qualified_relation);
    pfree(namespace_name);
    return query.data;
}

void
ii42_filter_collect_tid_keys(
    Relation heap_relation,
    Jsonb *filters,
    uint64 **keys_out,
    size_t *key_count_out
)
{
    Oid parameter_types[1] = {JSONBOID};
    Datum parameter_values[1];
    char parameter_nulls[1] = {' '};
    SPIPlanPtr plan = NULL;
    Portal portal = NULL;
    char *query;
    uint64 *keys = NULL;
    size_t capacity = 0;
    size_t count = 0;
    bool spi_connected = false;
    MemoryContext caller_context = CurrentMemoryContext;

    if (heap_relation == NULL || filters == NULL || keys_out == NULL ||
        key_count_out == NULL)
    {
        ereport(ERROR, (errmsg("invalid ii42 structured filter request")));
    }
    *keys_out = NULL;
    *key_count_out = 0;
    query = ii42_filter_build_query(heap_relation, filters);
    parameter_values[0] = JsonbPGetDatum(filters);

    PG_TRY();
    {
        int status = SPI_connect();

        if (status != SPI_OK_CONNECT)
        {
            ereport(ERROR, (errmsg("SPI_connect failed: %d", status)));
        }
        spi_connected = true;
        plan = SPI_prepare(query, 1, parameter_types);
        if (plan == NULL)
        {
            ereport(
                ERROR,
                (errmsg("could not prepare the ii42 structured filter"))
            );
        }
        portal = SPI_cursor_open(
            NULL,
            plan,
            parameter_values,
            parameter_nulls,
            true
        );
        if (portal == NULL)
        {
            ereport(
                ERROR,
                (errmsg("could not execute the ii42 structured filter"))
            );
        }
        for (;;)
        {
            SPI_cursor_fetch(portal, true, II42_FILTER_FETCH_ROWS);
            if (SPI_processed == 0)
            {
                if (SPI_tuptable != NULL)
                {
                    SPI_freetuptable(SPI_tuptable);
                }
                break;
            }
            if (count > SIZE_MAX - (size_t) SPI_processed ||
                count + (size_t) SPI_processed >
                    MaxAllocSize / sizeof(*keys))
            {
                ereport(ERROR, (errmsg("ii42 filter result is too large")));
            }
            if (count + (size_t) SPI_processed > capacity)
            {
                size_t required = count + (size_t) SPI_processed;
                size_t next = capacity == 0 ? 4096 : capacity;

                while (next < required)
                {
                    if (next > MaxAllocSize / sizeof(*keys) / 2)
                    {
                        next = required;
                        break;
                    }
                    next *= 2;
                }
                keys = keys == NULL
                    ? MemoryContextAlloc(
                        caller_context,
                        sizeof(*keys) * next
                    )
                    : repalloc(keys, sizeof(*keys) * next);
                capacity = next;
            }
            for (uint64 row = 0; row < SPI_processed; row++)
            {
                bool is_null;
                Datum datum = SPI_getbinval(
                    SPI_tuptable->vals[row],
                    SPI_tuptable->tupdesc,
                    1,
                    &is_null
                );
                ItemPointer tid;

                if (is_null)
                {
                    ereport(ERROR, (errmsg("ii42 filter returned a null TID")));
                }
                tid = DatumGetItemPointer(datum);
                if (!ItemPointerIsValid(tid))
                {
                    ereport(
                        ERROR,
                        (errmsg("ii42 filter returned an invalid TID"))
                    );
                }
                keys[count++] = ii42_filter_tid_key(tid);
            }
            SPI_freetuptable(SPI_tuptable);
            CHECK_FOR_INTERRUPTS();
        }
        SPI_cursor_close(portal);
        portal = NULL;
        SPI_freeplan(plan);
        plan = NULL;
        SPI_finish();
        spi_connected = false;
    }
    PG_CATCH();
    {
        if (portal != NULL)
        {
            SPI_cursor_close(portal);
        }
        if (plan != NULL)
        {
            SPI_freeplan(plan);
        }
        if (spi_connected)
        {
            SPI_finish();
        }
        if (keys != NULL)
        {
            pfree(keys);
        }
        pfree(query);
        PG_RE_THROW();
    }
    PG_END_TRY();

    pfree(query);
    if (count > 1)
    {
        size_t unique_count = 1;

        qsort(keys, count, sizeof(*keys), ii42_filter_compare_tid_keys);
        for (size_t index = 1; index < count; index++)
        {
            if (keys[index] != keys[unique_count - 1])
            {
                keys[unique_count++] = keys[index];
            }
        }
        count = unique_count;
    }
    if (count > 0 && capacity > count)
    {
        keys = repalloc(keys, sizeof(*keys) * count);
    }
    if (keys == NULL)
    {
        keys = palloc(1);
    }
    *keys_out = keys;
    *key_count_out = count;
}
