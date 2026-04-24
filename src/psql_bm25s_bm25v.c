#include "postgres.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>

#include "access/htup_details.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "funcapi.h"
#include "miscadmin.h"
#include "storage/fd.h"
#include "utils/acl.h"
#include "utils/array.h"
#include "utils/builtins.h"

PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_inspect);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_inspect_bytes);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2_bytes);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2_explain_bytes);

#define PSQL_BM25S_BM25V_SEGMENT_MAGIC "BM25VSG1"
#define PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES UINT32_C(128)
#define PSQL_BM25S_BM25V_SEGMENT_VERSION UINT32_C(1)

typedef struct psql_bm25s_bm25v_segment_view
{
    uint8_t *data;
    size_t file_size;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t levels;
    uint32_t dimensions;
    uint32_t code_bytes_per_record;
    uint32_t full_vector_bytes_per_record;
    uint64_t generation_id;
    uint64_t base_records;
    uint64_t mins_offset;
    uint64_t steps_offset;
    uint64_t errors_offset;
    uint64_t doc_ids_offset;
    uint64_t codes_offset;
    uint64_t total_bytes;
} psql_bm25s_bm25v_segment_view;

typedef struct psql_bm25s_bm25v_candidate
{
    uint64_t doc_id;
    float lower_bound;
} psql_bm25s_bm25v_candidate;

typedef struct psql_bm25s_bm25v_query_result
{
    psql_bm25s_bm25v_candidate *candidates;
    size_t len;
    size_t pos;
    float gate;
    uint64_t generation_id;
    uint64_t scanned_records;
    uint64_t compressed_bytes_scanned;
    uint64_t full_vector_bytes_rerank;
} psql_bm25s_bm25v_query_result;

typedef struct psql_bm25s_bm25v_inspect_state
{
    bool returned;
    psql_bm25s_bm25v_segment_view segment;
} psql_bm25s_bm25v_inspect_state;

typedef struct psql_bm25s_bm25v_explain_state
{
    bool returned;
    psql_bm25s_bm25v_query_result result;
} psql_bm25s_bm25v_explain_state;

static uint32_t
psql_bm25s_bm25v_read_u32_le(const uint8_t *ptr)
{
    return ((uint32_t) ptr[0]) |
        (((uint32_t) ptr[1]) << 8) |
        (((uint32_t) ptr[2]) << 16) |
        (((uint32_t) ptr[3]) << 24);
}

static uint64_t
psql_bm25s_bm25v_read_u64_le(const uint8_t *ptr)
{
    uint64_t lo = psql_bm25s_bm25v_read_u32_le(ptr);
    uint64_t hi = psql_bm25s_bm25v_read_u32_le(ptr + 4);

    return lo | (hi << 32);
}

static bool
psql_bm25s_bm25v_add_u64(uint64_t left, uint64_t right, uint64_t *out)
{
    if (UINT64_MAX - left < right)
    {
        return false;
    }
    *out = left + right;
    return true;
}

static bool
psql_bm25s_bm25v_mul_u64(uint64_t left, uint64_t right, uint64_t *out)
{
    if (left != 0 && right > UINT64_MAX / left)
    {
        return false;
    }
    *out = left * right;
    return true;
}

static int64
psql_bm25s_bm25v_i64(uint64_t value, const char *field_name)
{
    if (value > (uint64_t) PG_INT64_MAX)
    {
        ereport(
            ERROR,
            (
                errmsg("BM25v segment %s is too large for int8", field_name)
            )
        );
    }
    return (int64) value;
}

static bool
psql_bm25s_bm25v_range_valid(
    uint64_t file_size,
    uint64_t offset,
    uint64_t length
)
{
    if (offset > file_size)
    {
        return false;
    }
    return length <= file_size - offset;
}

static uint8_t *
psql_bm25s_bm25v_read_file(text *path_text, size_t *size_out)
{
    char *path = text_to_cstring(path_text);
    FILE *file;
    long file_size;
    uint8_t *data;

    if (!superuser())
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
                errmsg("BM25v external segment diagnostics require superuser")
            )
        );
    }

    file = AllocateFile(path, "rb");
    if (file == NULL)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not open BM25v segment file \"%s\": %m", path)
            )
        );
    }

    if (fseek(file, 0, SEEK_END) != 0)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not seek BM25v segment file \"%s\": %m", path)
            )
        );
    }
    errno = 0;
    file_size = ftell(file);
    if (file_size < 0 || errno != 0)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not size BM25v segment file \"%s\": %m", path)
            )
        );
    }
    if (file_size < (long) PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        FreeFile(file);
        ereport(ERROR, (errmsg("BM25v segment file is too small")));
    }
    if (fseek(file, 0, SEEK_SET) != 0)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not rewind BM25v segment file \"%s\": %m", path)
            )
        );
    }

    data = palloc((Size) file_size);
    if (fread(data, 1, (size_t) file_size, file) != (size_t) file_size)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not read BM25v segment file \"%s\": %m", path)
            )
        );
    }
    FreeFile(file);

    *size_out = (size_t) file_size;
    return data;
}

static void
psql_bm25s_bm25v_validate_canonical_layout(
    psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t dim = segment->dimensions;
    uint64_t records = segment->base_records;
    uint64_t mins_offset = PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES;
    uint64_t steps_offset;
    uint64_t errors_offset;
    uint64_t doc_ids_offset;
    uint64_t codes_offset;
    uint64_t total_bytes;
    uint64_t dim_floats;
    uint64_t record_errors;
    uint64_t record_doc_ids;
    uint64_t code_bytes;

    if (!psql_bm25s_bm25v_mul_u64(dim, sizeof(float), &dim_floats) ||
        !psql_bm25s_bm25v_mul_u64(records, sizeof(float), &record_errors) ||
        !psql_bm25s_bm25v_mul_u64(records, sizeof(uint64_t), &record_doc_ids) ||
        !psql_bm25s_bm25v_mul_u64(
            records,
            segment->code_bytes_per_record,
            &code_bytes
        ) ||
        !psql_bm25s_bm25v_add_u64(mins_offset, dim_floats, &steps_offset) ||
        !psql_bm25s_bm25v_add_u64(steps_offset, dim_floats, &errors_offset) ||
        !psql_bm25s_bm25v_add_u64(
            errors_offset,
            record_errors,
            &doc_ids_offset
        ) ||
        !psql_bm25s_bm25v_add_u64(
            doc_ids_offset,
            record_doc_ids,
            &codes_offset
        ) ||
        !psql_bm25s_bm25v_add_u64(codes_offset, code_bytes, &total_bytes))
    {
        ereport(ERROR, (errmsg("BM25v segment canonical layout overflows")));
    }

    if (segment->mins_offset != mins_offset ||
        segment->steps_offset != steps_offset ||
        segment->errors_offset != errors_offset ||
        segment->doc_ids_offset != doc_ids_offset ||
        segment->codes_offset != codes_offset ||
        segment->total_bytes != total_bytes)
    {
        ereport(
            ERROR,
            (errmsg("BM25v segment offsets do not match V1 canonical layout"))
        );
    }

    if (!psql_bm25s_bm25v_range_valid(segment->file_size, mins_offset, dim_floats) ||
        !psql_bm25s_bm25v_range_valid(segment->file_size, steps_offset, dim_floats) ||
        !psql_bm25s_bm25v_range_valid(
            segment->file_size,
            errors_offset,
            record_errors
        ) ||
        !psql_bm25s_bm25v_range_valid(
            segment->file_size,
            doc_ids_offset,
            record_doc_ids
        ) ||
        !psql_bm25s_bm25v_range_valid(segment->file_size, codes_offset, code_bytes))
    {
        ereport(ERROR, (errmsg("BM25v segment contains invalid ranges")));
    }
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_parse_segment(uint8_t *data, size_t file_size)
{
    psql_bm25s_bm25v_segment_view segment;
    const uint8_t *header;

    memset(&segment, 0, sizeof(segment));
    if (file_size < PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v segment is too small")));
    }
    segment.data = data;
    segment.file_size = file_size;
    header = segment.data;

    if (memcmp(header, PSQL_BM25S_BM25V_SEGMENT_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v segment magic")));
    }

    segment.version = psql_bm25s_bm25v_read_u32_le(header + 8);
    segment.header_bytes = psql_bm25s_bm25v_read_u32_le(header + 12);
    segment.flags = psql_bm25s_bm25v_read_u32_le(header + 16);
    segment.levels = psql_bm25s_bm25v_read_u32_le(header + 20);
    segment.dimensions = psql_bm25s_bm25v_read_u32_le(header + 24);
    segment.code_bytes_per_record =
        psql_bm25s_bm25v_read_u32_le(header + 28);
    segment.full_vector_bytes_per_record =
        psql_bm25s_bm25v_read_u32_le(header + 32);
    segment.generation_id = psql_bm25s_bm25v_read_u64_le(header + 40);
    segment.base_records = psql_bm25s_bm25v_read_u64_le(header + 48);
    segment.mins_offset = psql_bm25s_bm25v_read_u64_le(header + 56);
    segment.steps_offset = psql_bm25s_bm25v_read_u64_le(header + 64);
    segment.errors_offset = psql_bm25s_bm25v_read_u64_le(header + 72);
    segment.doc_ids_offset = psql_bm25s_bm25v_read_u64_le(header + 80);
    segment.codes_offset = psql_bm25s_bm25v_read_u64_le(header + 88);
    segment.total_bytes = psql_bm25s_bm25v_read_u64_le(header + 96);

    if (segment.version != PSQL_BM25S_BM25V_SEGMENT_VERSION ||
        segment.header_bytes != PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("unsupported BM25v segment version/header")));
    }
    if (segment.levels < 2 || segment.levels > 256)
    {
        ereport(ERROR, (errmsg("unsupported BM25v scalar level count")));
    }
    if (segment.dimensions == 0)
    {
        ereport(ERROR, (errmsg("BM25v segment dimensions must be positive")));
    }
    if (segment.base_records == 0)
    {
        ereport(ERROR, (errmsg("BM25v segment base_records must be positive")));
    }
    if (segment.base_records > (uint64_t) SIZE_MAX)
    {
        ereport(ERROR, (errmsg("BM25v segment has too many records")));
    }
    if (segment.code_bytes_per_record != segment.dimensions)
    {
        ereport(ERROR, (errmsg("BM25v V1 expects one code byte per dimension")));
    }
    if (segment.total_bytes != (uint64_t) segment.file_size)
    {
        ereport(ERROR, (errmsg("BM25v segment total size mismatch")));
    }

    psql_bm25s_bm25v_validate_canonical_layout(&segment);
    return segment;
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_read_segment(text *path_text)
{
    size_t file_size = 0;
    uint8_t *data = psql_bm25s_bm25v_read_file(path_text, &file_size);

    return psql_bm25s_bm25v_parse_segment(data, file_size);
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_read_segment_bytes(bytea *segment_bytes)
{
    Size size;
    uint8_t *data;

    size = VARSIZE_ANY_EXHDR(segment_bytes);
    if (size < PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v segment bytea is too small")));
    }
    data = palloc(size);
    memcpy(data, VARDATA_ANY(segment_bytes), size);
    return psql_bm25s_bm25v_parse_segment(data, size);
}

static float *
psql_bm25s_bm25v_read_query_vector(
    ArrayType *array,
    uint32_t expected_dimensions
)
{
    Datum *datums;
    bool *nulls;
    int nelems;
    int i;
    float *query;

    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("query_vector must be a one-dimensional real[]")));
    }
    if (expected_dimensions > (uint32_t) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("BM25v segment dimensions exceed int4 range")));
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

    if (nelems != (int) expected_dimensions)
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "query_vector length must match BM25v segment dimensions"
                )
            )
        );
    }

    query = palloc(sizeof(*query) * (size_t) nelems);
    for (i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("query_vector cannot contain NULLs")));
        }
        query[i] = DatumGetFloat4(datums[i]);
    }

    pfree(datums);
    pfree(nulls);
    return query;
}

static float
psql_bm25s_bm25v_l2_code(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
    size_t i;
    float sum = 0.0f;

    for (i = 0; i < dimensions; i++)
    {
        float rebuilt = mins[i] + ((float) code[i] * steps[i]);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }

    return sqrtf(sum);
}

static void
psql_bm25s_bm25v_topk_upper_push(
    float *values,
    size_t *count,
    size_t k,
    float value
)
{
    size_t i;
    size_t worst = 0;

    if (*count < k)
    {
        values[*count] = value;
        *count += 1;
        return;
    }

    for (i = 1; i < k; i++)
    {
        if (values[i] > values[worst])
        {
            worst = i;
        }
    }
    if (value < values[worst])
    {
        values[worst] = value;
    }
}

static float
psql_bm25s_bm25v_topk_upper_gate(const float *values, size_t count)
{
    size_t i;
    float worst = values[0];

    for (i = 1; i < count; i++)
    {
        if (values[i] > worst)
        {
            worst = values[i];
        }
    }
    return worst;
}

static void
psql_bm25s_bm25v_candidate_append(
    psql_bm25s_bm25v_query_result *result,
    size_t *capacity,
    uint64_t doc_id,
    float lower_bound
)
{
    if (result->len == *capacity)
    {
        size_t new_capacity = *capacity == 0 ? 64 : *capacity * 2;

        if (new_capacity < *capacity ||
            new_capacity > MaxAllocSize / sizeof(*result->candidates))
        {
            ereport(ERROR, (errmsg("too many BM25v candidates")));
        }
        if (result->candidates == NULL)
        {
            result->candidates = palloc(
                sizeof(*result->candidates) * new_capacity
            );
        }
        else
        {
            result->candidates = repalloc(
                result->candidates,
                sizeof(*result->candidates) * new_capacity
            );
        }
        *capacity = new_capacity;
    }

    result->candidates[result->len].doc_id = doc_id;
    result->candidates[result->len].lower_bound = lower_bound;
    result->len += 1;
}

static int
psql_bm25s_bm25v_candidate_cmp(const void *left_arg, const void *right_arg)
{
    const psql_bm25s_bm25v_candidate *left = left_arg;
    const psql_bm25s_bm25v_candidate *right = right_arg;

    if (left->lower_bound < right->lower_bound)
    {
        return -1;
    }
    if (left->lower_bound > right->lower_bound)
    {
        return 1;
    }
    if (left->doc_id < right->doc_id)
    {
        return -1;
    }
    if (left->doc_id > right->doc_id)
    {
        return 1;
    }
    return 0;
}

static psql_bm25s_bm25v_query_result *
psql_bm25s_bm25v_scan_l2(
    psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    int32 k_arg
)
{
    psql_bm25s_bm25v_query_result *result;
    const float *mins = (const float *) (segment->data + segment->mins_offset);
    const float *steps = (const float *) (segment->data + segment->steps_offset);
    const float *errors = (const float *) (segment->data + segment->errors_offset);
    const uint8_t *codes = segment->data + segment->codes_offset;
    size_t records = (size_t) segment->base_records;
    size_t dimensions = (size_t) segment->dimensions;
    size_t stride = (size_t) segment->code_bytes_per_record;
    size_t k;
    size_t topk_count = 0;
    size_t candidate_capacity = 0;
    float *topk;
    size_t i;

    if (k_arg <= 0)
    {
        ereport(ERROR, (errmsg("k must be positive")));
    }

    k = (size_t) k_arg;
    if (k > records)
    {
        k = records;
    }

    result = palloc0(sizeof(*result));
    result->generation_id = segment->generation_id;
    result->scanned_records = segment->base_records;
    result->compressed_bytes_scanned = (
        segment->base_records * segment->code_bytes_per_record * 2ULL
    );

    topk = palloc(sizeof(*topk) * k);
    for (i = 0; i < records; i++)
    {
        const uint8_t *code = codes + (i * stride);
        float approx = psql_bm25s_bm25v_l2_code(
            code,
            mins,
            steps,
            query,
            dimensions
        );
        float upper = approx + errors[i];

        psql_bm25s_bm25v_topk_upper_push(topk, &topk_count, k, upper);
    }
    result->gate = psql_bm25s_bm25v_topk_upper_gate(topk, topk_count);

    for (i = 0; i < records; i++)
    {
        const uint8_t *code = codes + (i * stride);
        const uint8_t *doc_id_ptr = (
            segment->data + segment->doc_ids_offset + (i * sizeof(uint64_t))
        );
        float approx = psql_bm25s_bm25v_l2_code(
            code,
            mins,
            steps,
            query,
            dimensions
        );
        float lower = approx - errors[i];

        if (lower < 0.0f)
        {
            lower = 0.0f;
        }
        if (lower <= result->gate)
        {
            psql_bm25s_bm25v_candidate_append(
                result,
                &candidate_capacity,
                psql_bm25s_bm25v_read_u64_le(doc_id_ptr),
                lower
            );
        }
    }

    result->full_vector_bytes_rerank = (
        (uint64_t) result->len * segment->full_vector_bytes_per_record
    );

    if (result->len > 1)
    {
        qsort(
            result->candidates,
            result->len,
            sizeof(*result->candidates),
            psql_bm25s_bm25v_candidate_cmp
        );
    }
    pfree(topk);
    return result;
}

Datum
psql_bm25s_bm25v_segment_inspect(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->segment = psql_bm25s_bm25v_read_segment(path_text);
        pfree(state->segment.data);
        state->segment.data = NULL;
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[17];
        bool nulls[17] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_segment_view *segment = &state->segment;
        uint64_t code_payload_bytes = (
            segment->base_records * segment->code_bytes_per_record
        );
        uint64_t full_vector_bytes = (
            segment->base_records * segment->full_vector_bytes_per_record
        );

        values[0] = CStringGetTextDatum("bm25v_segment_v1");
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->generation_id,
            "generation_id"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->base_records,
            "base_records"
        ));
        values[3] = Int32GetDatum((int32) segment->dimensions);
        values[4] = Int32GetDatum((int32) segment->levels);
        values[5] = Int32GetDatum((int32) segment->code_bytes_per_record);
        values[6] = Int32GetDatum((int32) segment->full_vector_bytes_per_record);
        values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->total_bytes,
            "total_bytes"
        ));
        values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
            code_payload_bytes,
            "code_payload_bytes"
        ));
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            full_vector_bytes,
            "full_vector_bytes"
        ));
        values[10] = Float8GetDatum(full_vector_bytes == 0 ? 0.0 :
            (double) segment->total_bytes / (double) full_vector_bytes);
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->mins_offset,
            "mins_offset"
        ));
        values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->steps_offset,
            "steps_offset"
        ));
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->errors_offset,
            "errors_offset"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->doc_ids_offset,
            "doc_ids_offset"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->codes_offset,
            "codes_offset"
        ));
        values[16] = Int32GetDatum((int32) segment->flags);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

Datum
psql_bm25s_bm25v_segment_inspect_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        pfree(state->segment.data);
        state->segment.data = NULL;
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[17];
        bool nulls[17] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_segment_view *segment = &state->segment;
        uint64_t code_payload_bytes = (
            segment->base_records * segment->code_bytes_per_record
        );
        uint64_t full_vector_bytes = (
            segment->base_records * segment->full_vector_bytes_per_record
        );

        values[0] = CStringGetTextDatum("bm25v_segment_v1");
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->generation_id,
            "generation_id"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->base_records,
            "base_records"
        ));
        values[3] = Int32GetDatum((int32) segment->dimensions);
        values[4] = Int32GetDatum((int32) segment->levels);
        values[5] = Int32GetDatum((int32) segment->code_bytes_per_record);
        values[6] = Int32GetDatum((int32) segment->full_vector_bytes_per_record);
        values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->total_bytes,
            "total_bytes"
        ));
        values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
            code_payload_bytes,
            "code_payload_bytes"
        ));
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            full_vector_bytes,
            "full_vector_bytes"
        ));
        values[10] = Float8GetDatum(full_vector_bytes == 0 ? 0.0 :
            (double) segment->total_bytes / (double) full_vector_bytes);
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->mins_offset,
            "mins_offset"
        ));
        values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->steps_offset,
            "steps_offset"
        ));
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->errors_offset,
            "errors_offset"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->doc_ids_offset,
            "doc_ids_offset"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->codes_offset,
            "codes_offset"
        ));
        values[16] = Int32GetDatum((int32) segment->flags);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

Datum
psql_bm25s_bm25v_segment_query_l2(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_query_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment(path_text);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        pfree(query);
        pfree(segment.data);
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[5];
        bool nulls[5] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].lower_bound);
        values[3] = Float4GetDatum(result->gate);
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

Datum
psql_bm25s_bm25v_segment_query_l2_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_query_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        pfree(query);
        pfree(segment.data);
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[5];
        bool nulls[5] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].lower_bound);
        values[3] = Float4GetDatum(result->gate);
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

Datum
psql_bm25s_bm25v_segment_query_l2_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_explain_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;
        psql_bm25s_bm25v_query_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment(path_text);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        state = palloc0(sizeof(*state));
        state->result = *result;
        pfree(query);
        pfree(segment.data);
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[9];
        bool nulls[9] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_query_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scanned_records,
            "scanned_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "candidate_records"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->compressed_bytes_scanned,
            "compressed_bytes_scanned"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->full_vector_bytes_rerank,
            "full_vector_bytes_rerank"
        ));
        values[5] = Float4GetDatum(result->gate);
        values[6] = CStringGetTextDatum("scalar");
        values[7] = CStringGetTextDatum("upper-lower-bound");
        values[8] = CStringGetTextDatum("full-segment-scan");

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

Datum
psql_bm25s_bm25v_segment_query_l2_explain_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_explain_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;
        psql_bm25s_bm25v_query_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        state = palloc0(sizeof(*state));
        state->result = *result;
        pfree(query);
        pfree(segment.data);
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[9];
        bool nulls[9] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_query_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scanned_records,
            "scanned_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "candidate_records"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->compressed_bytes_scanned,
            "compressed_bytes_scanned"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->full_vector_bytes_rerank,
            "full_vector_bytes_rerank"
        ));
        values[5] = Float4GetDatum(result->gate);
        values[6] = CStringGetTextDatum("scalar");
        values[7] = CStringGetTextDatum("upper-lower-bound");
        values[8] = CStringGetTextDatum("full-segment-scan");

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}
