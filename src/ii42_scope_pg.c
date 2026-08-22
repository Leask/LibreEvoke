#include "postgres.h"

#include <stdlib.h>
#include <string.h>

#include "access/table.h"
#include "access/tableam.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_type_d.h"
#include "executor/executor.h"
#include "executor/tuptable.h"
#include "funcapi.h"
#include "miscadmin.h"
#include "parser/parse_oper.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/lsyscache.h"
#include "utils/snapmgr.h"
#include "utils/tuplesort.h"

#include "ii42_scope.h"
#include "ii42_scope_pg.h"

#define II42_SCOPE_SORT_MEMORY_MAX_KB (256 * 1024)

typedef struct ii42_scope_pg_column
{
    ii42_scope_column serialized;
    Oid output_function;
    bool output_is_varlena;
    int16 element_length;
    bool element_by_value;
    char element_alignment;
} ii42_scope_pg_column;

typedef struct ii42_scope_pg_value
{
    uint32 column_index;
    uint8 kind;
    uint8 *value;
    uint32 value_size;
    uint8 *gram_value;
    uint32 gram_value_size;
    uint32 *documents;
    uint32 document_count;
    uint32 document_capacity;
} ii42_scope_pg_value;

static void
ii42_scope_pg_values_free(
    ii42_scope_pg_value *values,
    uint32 value_count
)
{
    if (values == NULL)
    {
        return;
    }
    for (uint32 value = 0; value < value_count; value++)
    {
        free(values[value].value);
        free(values[value].gram_value);
        free(values[value].documents);
    }
    free(values);
}

static void
ii42_scope_pg_columns_free(
    ii42_scope_pg_column *columns,
    uint32 column_count
)
{
    if (columns == NULL)
    {
        return;
    }
    for (uint32 column = 0; column < column_count; column++)
    {
        free((void *) columns[column].serialized.name);
    }
    free(columns);
}

static ii42_status
ii42_scope_pg_put_value(
    Tuplesortstate *sort,
    TupleTableSlot *slot,
    uint32 column_index,
    uint8 kind,
    Oid output_function,
    Datum value,
    uint32 document_id
)
{
    char *output = OidOutputFunctionCall(output_function, value);
    text *text_value;

    if (output == NULL)
    {
        return II42_ERR_FORMAT;
    }
    text_value = cstring_to_text(output);
    ExecClearTuple(slot);
    slot->tts_values[0] = Int32GetDatum((int32) column_index);
    slot->tts_values[1] = Int32GetDatum((int32) kind);
    slot->tts_values[2] = PointerGetDatum(text_value);
    slot->tts_values[3] = Int32GetDatum((int32) document_id);
    for (uint32 attribute = 0; attribute < 4; attribute++)
    {
        slot->tts_isnull[attribute] = false;
    }
    ExecStoreVirtualTuple(slot);
    tuplesort_puttupleslot(sort, slot);
    ExecClearTuple(slot);
    pfree(text_value);
    pfree(output);
    return II42_OK;
}

static ii42_status
ii42_scope_pg_append_document(
    ii42_scope_pg_value *value,
    uint32 document_id
)
{
    uint32 capacity;
    uint32 *documents;

    if (value->document_count > 0 &&
        value->documents[value->document_count - 1U] == document_id)
    {
        return II42_OK;
    }
    if (value->document_count == value->document_capacity)
    {
        capacity = value->document_capacity == 0
            ? 16
            : value->document_capacity <= UINT32_MAX / 2U
                ? value->document_capacity * 2U
                : UINT32_MAX;
        if (capacity <= value->document_capacity ||
            (uint64) capacity * sizeof(*documents) > SIZE_MAX)
        {
            return II42_ERR_RANGE;
        }
        documents = realloc(
            value->documents,
            (size_t) capacity * sizeof(*documents)
        );
        if (documents == NULL)
        {
            return II42_ERR_NOMEM;
        }
        value->documents = documents;
        value->document_capacity = capacity;
    }
    value->documents[value->document_count++] = document_id;
    return II42_OK;
}

static ii42_status
ii42_scope_pg_start_value(
    ii42_scope_pg_value **values,
    uint32 *value_count,
    uint32 *value_capacity,
    uint32 column_index,
    uint8 kind,
    const uint8 *value,
    uint32 value_size,
    ii42_scope_pg_value **value_out
)
{
    ii42_scope_pg_value *resized;
    ii42_scope_pg_value *entry;
    uint32 capacity;

    if (*value_count == *value_capacity)
    {
        capacity = *value_capacity == 0
            ? 64
            : *value_capacity <= UINT32_MAX / 2U
                ? *value_capacity * 2U
                : UINT32_MAX;
        if (capacity <= *value_capacity ||
            (uint64) capacity * sizeof(*resized) > SIZE_MAX)
        {
            return II42_ERR_RANGE;
        }
        resized = realloc(
            *values,
            (size_t) capacity * sizeof(*resized)
        );
        if (resized == NULL)
        {
            return II42_ERR_NOMEM;
        }
        memset(
            resized + *value_capacity,
            0,
            (size_t) (capacity - *value_capacity) * sizeof(*resized)
        );
        *values = resized;
        *value_capacity = capacity;
    }
    entry = &(*values)[(*value_count)++];
    entry->column_index = column_index;
    entry->kind = kind;
    entry->value_size = value_size;
    entry->value = malloc(value_size == 0 ? 1U : value_size);
    if (entry->value == NULL)
    {
        return II42_ERR_NOMEM;
    }
    if (value_size > 0)
    {
        memcpy(entry->value, value, value_size);
    }
    *value_out = entry;
    return II42_OK;
}

static bool
ii42_scope_pg_value_is_ascii(const ii42_scope_pg_value *value)
{
    for (uint32 offset = 0; offset < value->value_size; offset++)
    {
        if (value->value[offset] >= UINT8_C(0x80))
        {
            return false;
        }
    }
    return true;
}

static ii42_status
ii42_scope_pg_prepare_gram_value(
    const ii42_scope_pg_column *column,
    ii42_scope_pg_value *value,
    ii42_scope_value *serialized
)
{
    text *input;
    text *folded;
    Size folded_size;

    if (!OidIsValid(column->serialized.collation_oid))
    {
        return II42_OK;
    }
    if (value->value_size > INT_MAX)
    {
        return II42_ERR_RANGE;
    }
    if (ii42_scope_pg_value_is_ascii(value))
    {
        serialized->gram_value = value->value;
        serialized->gram_value_size = value->value_size;
        return II42_OK;
    }
    input = cstring_to_text_with_len(
        (const char *) value->value,
        value->value_size
    );
    folded = DatumGetTextPP(DirectFunctionCall1Coll(
        lower,
        column->serialized.collation_oid,
        PointerGetDatum(input)
    ));
    folded_size = VARSIZE_ANY_EXHDR(folded);
    if (folded_size > UINT32_MAX)
    {
        if ((Pointer) folded != (Pointer) input)
        {
            pfree(folded);
        }
        pfree(input);
        return II42_ERR_RANGE;
    }
    value->gram_value = malloc(folded_size == 0 ? 1U : folded_size);
    if (value->gram_value == NULL)
    {
        if ((Pointer) folded != (Pointer) input)
        {
            pfree(folded);
        }
        pfree(input);
        return II42_ERR_NOMEM;
    }
    if (folded_size > 0)
    {
        memcpy(value->gram_value, VARDATA_ANY(folded), folded_size);
    }
    value->gram_value_size = (uint32) folded_size;
    serialized->gram_value = value->gram_value;
    serialized->gram_value_size = value->gram_value_size;
    if ((Pointer) folded != (Pointer) input)
    {
        pfree(folded);
    }
    pfree(input);
    return II42_OK;
}

ii42_status
ii42_scope_build_for_index(
    Relation index_relation,
    const ItemPointerData *document_tids,
    uint32 document_count,
    uint64 source_authority_checksum,
    uint8 **bytes_out,
    size_t *size_out
)
{
    AttrNumber sort_attnums[4] = {1, 2, 3, 4};
    Oid sort_operators[4];
    Oid sort_collations[4] = {
        InvalidOid,
        InvalidOid,
        C_COLLATION_OID,
        InvalidOid
    };
    bool nulls_first[4] = {false, false, false, false};
    Relation heap_relation = NULL;
    TupleDesc sort_desc = NULL;
    TupleTableSlot *heap_slot = NULL;
    TupleTableSlot *input_slot = NULL;
    TupleTableSlot *output_slot = NULL;
    Tuplesortstate *sort = NULL;
    ii42_scope_pg_column *columns = NULL;
    ii42_scope_column *serialized_columns = NULL;
    ii42_scope_pg_value *values = NULL;
    ii42_scope_value *serialized_values = NULL;
    uint32 value_count = 0;
    uint32 value_capacity = 0;
    uint32 key_count;
    uint32 total_count;
    uint32 column_count;
    ii42_status status = II42_OK;

    if (index_relation == NULL || index_relation->rd_index == NULL ||
        document_tids == NULL || document_count == 0 ||
        source_authority_checksum == 0 || bytes_out == NULL ||
        size_out == NULL)
    {
        return II42_ERR_INVALID;
    }
    *bytes_out = NULL;
    *size_out = 0;
    key_count = index_relation->rd_index->indnkeyatts;
    total_count = index_relation->rd_index->indnatts;
    if (total_count < key_count)
    {
        return II42_ERR_FORMAT;
    }
    column_count = total_count - key_count;
    if (column_count == 0)
    {
        return II42_OK;
    }
    columns = calloc(column_count, sizeof(*columns));
    if (columns == NULL)
    {
        return II42_ERR_NOMEM;
    }
    heap_relation = table_open(
        index_relation->rd_index->indrelid,
        AccessShareLock
    );
    for (uint32 column = 0; column < column_count; column++)
    {
        uint32 index_attribute = key_count + column;
        AttrNumber heap_attribute =
            index_relation->rd_index->indkey.values[index_attribute];
        Form_pg_attribute attribute;
        Oid output_type;
        char *name;

        if (heap_attribute <= 0 ||
            heap_attribute > RelationGetDescr(heap_relation)->natts)
        {
            status = II42_ERR_FORMAT;
            goto cleanup;
        }
        attribute = TupleDescAttr(
            RelationGetDescr(heap_relation),
            heap_attribute - 1
        );
        if (attribute->attisdropped)
        {
            status = II42_ERR_FORMAT;
            goto cleanup;
        }
        name = strdup(NameStr(attribute->attname));
        if (name == NULL)
        {
            status = II42_ERR_NOMEM;
            goto cleanup;
        }
        columns[column].serialized.index_attribute =
            (uint16) (index_attribute + 1U);
        columns[column].serialized.heap_attribute = heap_attribute;
        columns[column].serialized.type_oid = attribute->atttypid;
        columns[column].serialized.element_type_oid =
            get_element_type(attribute->atttypid);
        columns[column].serialized.collation_oid = attribute->attcollation;
        columns[column].serialized.type_modifier = attribute->atttypmod;
        columns[column].serialized.name = (const uint8 *) name;
        if (strlen(name) > UINT32_MAX)
        {
            free(name);
            status = II42_ERR_RANGE;
            goto cleanup;
        }
        columns[column].serialized.name_size = (uint32) strlen(name);
        output_type = columns[column].serialized.element_type_oid == InvalidOid
            ? attribute->atttypid
            : columns[column].serialized.element_type_oid;
        getTypeOutputInfo(
            output_type,
            &columns[column].output_function,
            &columns[column].output_is_varlena
        );
        if (columns[column].serialized.element_type_oid != InvalidOid)
        {
            get_typlenbyvalalign(
                columns[column].serialized.element_type_oid,
                &columns[column].element_length,
                &columns[column].element_by_value,
                &columns[column].element_alignment
            );
        }
    }

    sort_desc = CreateTemplateTupleDesc(4);
    TupleDescInitEntry(sort_desc, 1, "scope_column", INT4OID, -1, 0);
    TupleDescInitEntry(sort_desc, 2, "scope_kind", INT4OID, -1, 0);
    TupleDescInitEntry(sort_desc, 3, "scope_value", TEXTOID, -1, 0);
    TupleDescInitEntry(sort_desc, 4, "document_id", INT4OID, -1, 0);
    BlessTupleDesc(sort_desc);
    input_slot = MakeSingleTupleTableSlot(sort_desc, &TTSOpsVirtual);
    output_slot = MakeSingleTupleTableSlot(sort_desc, &TTSOpsMinimalTuple);
    get_sort_group_operators(
        INT4OID,
        true,
        false,
        false,
        &sort_operators[0],
        NULL,
        NULL,
        NULL
    );
    sort_operators[1] = sort_operators[0];
    get_sort_group_operators(
        TEXTOID,
        true,
        false,
        false,
        &sort_operators[2],
        NULL,
        NULL,
        NULL
    );
    sort_operators[3] = sort_operators[0];
    sort = tuplesort_begin_heap(
        sort_desc,
        4,
        sort_attnums,
        sort_operators,
        sort_collations,
        nulls_first,
        Min(maintenance_work_mem, II42_SCOPE_SORT_MEMORY_MAX_KB),
        NULL,
        TUPLESORT_NONE
    );

    heap_slot = table_slot_create(heap_relation, NULL);
    for (uint32 document = 0; document < document_count; document++)
    {
        ItemPointerData tid;

        if (!ItemPointerIsValid(&document_tids[document]))
        {
            continue;
        }
        tid = document_tids[document];
        ExecClearTuple(heap_slot);
        if (!table_tuple_fetch_row_version(
                heap_relation,
                &tid,
                GetActiveSnapshot(),
                heap_slot))
        {
            /*
             * A converged root can briefly retain an older tuple version
             * until retirement maintenance publishes its successor.  Scope
             * postings describe the active snapshot, so an invisible version
             * is omitted rather than treated as corrupt authority.
             */
            continue;
        }
        for (uint32 column = 0; column < column_count; column++)
        {
            ii42_scope_pg_column *scope_column = &columns[column];
            bool is_null;
            Datum datum = slot_getattr(
                heap_slot,
                scope_column->serialized.heap_attribute,
                &is_null
            );

            if (is_null)
            {
                continue;
            }
            if (scope_column->serialized.element_type_oid == InvalidOid)
            {
                status = ii42_scope_pg_put_value(
                    sort,
                    input_slot,
                    column,
                    II42_SCOPE_VALUE_SCALAR,
                    scope_column->output_function,
                    datum,
                    document
                );
            }
            else
            {
                Datum *elements = NULL;
                bool *nulls = NULL;
                int element_count = 0;

                deconstruct_array(
                    DatumGetArrayTypeP(datum),
                    scope_column->serialized.element_type_oid,
                    scope_column->element_length,
                    scope_column->element_by_value,
                    scope_column->element_alignment,
                    &elements,
                    &nulls,
                    &element_count
                );
                for (int element = 0;
                     status == II42_OK && element < element_count;
                     element++)
                {
                    if (!nulls[element])
                    {
                        status = ii42_scope_pg_put_value(
                            sort,
                            input_slot,
                            column,
                            II42_SCOPE_VALUE_ARRAY_ELEMENT,
                            scope_column->output_function,
                            elements[element],
                            document
                        );
                    }
                }
                if (elements != NULL)
                {
                    pfree(elements);
                }
                if (nulls != NULL)
                {
                    pfree(nulls);
                }
            }
            if (status != II42_OK)
            {
                goto cleanup;
            }
        }
        if ((document & UINT32_C(4095)) == 0)
        {
            CHECK_FOR_INTERRUPTS();
        }
    }

    tuplesort_performsort(sort);
    while (tuplesort_gettupleslot(
        sort,
        true,
        false,
        output_slot,
        NULL
    ))
    {
        bool is_null[4];
        uint32 column;
        uint8 kind;
        uint32 document;
        Datum value_datum;
        text *text_value;
        const uint8 *value_bytes;
        uint32 value_size;
        ii42_scope_pg_value *current = value_count == 0
            ? NULL
            : &values[value_count - 1U];

        column = (uint32) DatumGetInt32(
            slot_getattr(output_slot, 1, &is_null[0])
        );
        kind = (uint8) DatumGetInt32(
            slot_getattr(output_slot, 2, &is_null[1])
        );
        value_datum = slot_getattr(output_slot, 3, &is_null[2]);
        document = (uint32) DatumGetInt32(
            slot_getattr(output_slot, 4, &is_null[3])
        );
        if (is_null[0] || is_null[1] || is_null[2] || is_null[3] ||
            column >= column_count || document >= document_count)
        {
            status = II42_ERR_FORMAT;
            goto cleanup;
        }
        text_value = DatumGetTextPP(value_datum);
        value_bytes = (const uint8 *) VARDATA_ANY(text_value);
        value_size = VARSIZE_ANY_EXHDR(text_value);
        if (current == NULL || current->column_index != column ||
            current->kind != kind || current->value_size != value_size ||
            (value_size > 0 &&
             memcmp(current->value, value_bytes, value_size) != 0))
        {
            status = ii42_scope_pg_start_value(
                &values,
                &value_count,
                &value_capacity,
                column,
                kind,
                value_bytes,
                value_size,
                &current
            );
            if (status != II42_OK)
            {
                goto cleanup;
            }
            if (columns[column].serialized.value_count == 0)
            {
                columns[column].serialized.first_value = value_count - 1U;
            }
            columns[column].serialized.value_count++;
        }
        status = ii42_scope_pg_append_document(current, document);
        if (status != II42_OK)
        {
            goto cleanup;
        }
        ExecClearTuple(output_slot);
    }
    {
        uint32 next_value = 0;

        for (uint32 column = 0; column < column_count; column++)
        {
            if (columns[column].serialized.value_count == 0)
            {
                columns[column].serialized.first_value = next_value;
            }
            else if (columns[column].serialized.first_value != next_value)
            {
                status = II42_ERR_FORMAT;
                goto cleanup;
            }
            next_value += columns[column].serialized.value_count;
        }
        if (next_value != value_count)
        {
            status = II42_ERR_FORMAT;
            goto cleanup;
        }
    }
    serialized_columns = calloc(column_count, sizeof(*serialized_columns));
    serialized_values = calloc(
        value_count == 0 ? 1U : value_count,
        sizeof(*serialized_values)
    );
    if (serialized_columns == NULL || serialized_values == NULL)
    {
        status = II42_ERR_NOMEM;
        goto cleanup;
    }
    for (uint32 column = 0; column < column_count; column++)
    {
        serialized_columns[column] = columns[column].serialized;
    }
    for (uint32 value = 0; value < value_count; value++)
    {
        serialized_values[value].column_index = values[value].column_index;
        serialized_values[value].kind = values[value].kind;
        serialized_values[value].value = values[value].value;
        serialized_values[value].value_size = values[value].value_size;
        status = ii42_scope_pg_prepare_gram_value(
            &columns[values[value].column_index],
            &values[value],
            &serialized_values[value]
        );
        if (status != II42_OK)
        {
            goto cleanup;
        }
        serialized_values[value].documents = values[value].documents;
        serialized_values[value].document_count =
            values[value].document_count;
    }
    status = ii42_scope_serialize(
        source_authority_checksum,
        document_count,
        serialized_columns,
        column_count,
        serialized_values,
        value_count,
        bytes_out,
        size_out
    );

cleanup:
    if (sort != NULL)
    {
        tuplesort_end(sort);
    }
    if (input_slot != NULL)
    {
        ExecDropSingleTupleTableSlot(input_slot);
    }
    if (output_slot != NULL)
    {
        ExecDropSingleTupleTableSlot(output_slot);
    }
    if (heap_slot != NULL)
    {
        ExecDropSingleTupleTableSlot(heap_slot);
    }
    if (heap_relation != NULL)
    {
        table_close(heap_relation, AccessShareLock);
    }
    free(serialized_values);
    free(serialized_columns);
    ii42_scope_pg_values_free(values, value_count);
    ii42_scope_pg_columns_free(columns, column_count);
    if (status != II42_OK)
    {
        free(*bytes_out);
        *bytes_out = NULL;
        *size_out = 0;
    }
    return status;
}
