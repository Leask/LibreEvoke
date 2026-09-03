#include "postgres.h"

#include <math.h>

#include "access/genam.h"
#include "access/table.h"
#include "access/tableam.h"
#include "access/sysattr.h"
#include "catalog/dependency.h"
#include "catalog/namespace.h"
#include "catalog/pg_proc.h"
#include "commands/defrem.h"
#include "commands/explain.h"
#include "commands/explain_format.h"
#include "commands/extension.h"
#include "executor/executor.h"
#include "executor/tuptable.h"
#include "fmgr.h"
#include "nodes/extensible.h"
#include "nodes/bitmapset.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "optimizer/clauses.h"
#include "optimizer/pathnode.h"
#include "optimizer/paths.h"
#include "optimizer/planner.h"
#include "optimizer/optimizer.h"
#include "optimizer/restrictinfo.h"
#include "optimizer/tlist.h"
#include "parser/parsetree.h"
#include "utils/builtins.h"
#include "utils/array.h"
#include "utils/guc.h"
#include "utils/lsyscache.h"
#include "utils/snapmgr.h"

#include "ii42_am_query.h"
#include "ii42_am_options.h"
#include "ii42_filter.h"
#include "ii42_planner.h"

#define II42_PLANNER_NAME "II42 Search"
#define II42_PLANNER_RANK_FIRST_MIN_FILTER_ROWS 65536.0
#define II42_PLANNER_RANK_FIRST_MIN_FILTER_COST 100000.0
#define II42_PLANNER_RANK_FIRST_MAX_K 16384
#define II42_PLANNER_RANK_FIRST_SAFETY_FACTOR 2.5
#define II42_PLANNER_RANK_FIRST_MIN_MULTIPLIER 4

typedef struct ii42_planner_marker
{
    FuncExpr *function;
    TargetEntry *target;
    Oid index_oid;
} ii42_planner_marker;

typedef struct ii42_planner_state
{
    CustomScanState custom;
    ExprState *query_expression;
    ExprState *field_names_expression;
    ExprState *field_weights_expression;
    ExprState *limit_expression;
    ExprState *filter_qual;
    PlanState *filter_plan;
    TupleTableSlot *heap_slot;
    ItemPointerData *tids;
    float *scores;
    uint64 hit_count;
    uint64 next_hit;
    uint64 allowed_tid_count;
    uint64 rank_first_candidate_count;
    uint64 rank_first_match_count;
    double estimated_filter_cost;
    double estimated_filter_rows;
    double estimated_relation_rows;
    Oid index_oid;
    Oid relation_oid;
    bool rank_first_attempted;
    bool rank_first_used;
    bool rank_first_fallback;
    bool explain_only;
} ii42_planner_state;

static bool ii42_enable_planner_native = true;
static bool ii42_planner_initialized = false;
static create_upper_paths_hook_type ii42_previous_upper_paths_hook = NULL;

static Plan *ii42_plan_custom_path(
    PlannerInfo *root,
    RelOptInfo *rel,
    CustomPath *best_path,
    List *target_list,
    List *clauses,
    List *custom_plans
);
static Node *ii42_create_custom_scan_state(CustomScan *scan);
static void ii42_begin_custom_scan(
    CustomScanState *state,
    EState *estate,
    int flags
);
static TupleTableSlot *ii42_exec_custom_scan(CustomScanState *state);
static void ii42_end_custom_scan(CustomScanState *state);
static void ii42_rescan_custom_scan(CustomScanState *state);
static void ii42_explain_custom_scan(
    CustomScanState *state,
    List *ancestors,
    ExplainState *explain_state
);
static TupleTableSlot *ii42_custom_scan_next(ScanState *state);
static bool ii42_custom_scan_recheck(ScanState *state, TupleTableSlot *slot);

static const CustomPathMethods ii42_custom_path_methods = {
    .CustomName = II42_PLANNER_NAME,
    .PlanCustomPath = ii42_plan_custom_path
};

static const CustomScanMethods ii42_custom_scan_methods = {
    .CustomName = II42_PLANNER_NAME,
    .CreateCustomScanState = ii42_create_custom_scan_state
};

static const CustomExecMethods ii42_custom_exec_methods = {
    .CustomName = II42_PLANNER_NAME,
    .BeginCustomScan = ii42_begin_custom_scan,
    .ExecCustomScan = ii42_exec_custom_scan,
    .EndCustomScan = ii42_end_custom_scan,
    .ReScanCustomScan = ii42_rescan_custom_scan,
    .ExplainCustomScan = ii42_explain_custom_scan
};

static bool
ii42_is_rank_marker(FuncExpr *function)
{
    Oid extension_oid;
    char *function_name;
    bool matches;

    int argument_count;

    if (function == NULL)
    {
        return false;
    }
    argument_count = list_length(function->args);
    if (function->funcresulttype != FLOAT4OID ||
        (argument_count != 2 && argument_count != 4) ||
        exprType(linitial(function->args)) != REGCLASSOID ||
        exprType(lsecond(function->args)) != TEXTOID ||
        (argument_count == 4 &&
         (exprType(list_nth(function->args, 2)) != TEXTARRAYOID ||
          exprType(list_nth(function->args, 3)) != FLOAT4ARRAYOID)))
    {
        return false;
    }

    extension_oid = get_extension_oid("ii42", true);
    if (!OidIsValid(extension_oid) ||
        getExtensionOfObject(ProcedureRelationId, function->funcid) !=
            extension_oid)
    {
        return false;
    }

    function_name = get_func_name(function->funcid);
    matches = function_name != NULL &&
        strcmp(function_name, "ii42_query") == 0;
    if (function_name != NULL)
    {
        pfree(function_name);
    }
    return matches;
}

static bool
ii42_extract_rank_marker_from_target_list(
    List *target_list,
    List *sort_clauses,
    ii42_planner_marker *marker
)
{
    ListCell *sort_cell;

    foreach(sort_cell, sort_clauses)
    {
        SortGroupClause *sort_clause = lfirst_node(
            SortGroupClause,
            sort_cell
        );
        ListCell *target_cell;

        foreach(target_cell, target_list)
        {
            TargetEntry *target = lfirst_node(TargetEntry, target_cell);
            FuncExpr *function;
            Node *index_argument;
            char *sort_operator_name;

            if (target->ressortgroupref != sort_clause->tleSortGroupRef ||
                !IsA(target->expr, FuncExpr))
            {
                continue;
            }
            function = castNode(FuncExpr, target->expr);
            if (!ii42_is_rank_marker(function))
            {
                continue;
            }
            sort_operator_name = get_opname(sort_clause->sortop);
            if (sort_operator_name == NULL ||
                strcmp(sort_operator_name, ">") != 0)
            {
                if (sort_operator_name != NULL)
                {
                    pfree(sort_operator_name);
                }
                return false;
            }
            pfree(sort_operator_name);
            index_argument = linitial(function->args);
            if (!IsA(index_argument, Const) ||
                castNode(Const, index_argument)->constisnull)
            {
                return false;
            }
            marker->function = function;
            marker->target = target;
            marker->index_oid = DatumGetObjectId(
                castNode(Const, index_argument)->constvalue
            );
            return true;
        }
    }
    return false;
}

static bool
ii42_extract_rank_marker(
    PlannerInfo *root,
    ii42_planner_marker *marker
)
{
    memset(marker, 0, sizeof(*marker));
    if (ii42_extract_rank_marker_from_target_list(
            root->processed_tlist,
            root->parse->sortClause,
            marker
        ))
    {
        return true;
    }
    return ii42_extract_rank_marker_from_target_list(
        root->parse->targetList,
        root->parse->sortClause,
        marker
    );
}

static bool
ii42_relation_owns_index(RelOptInfo *relation, Oid index_oid)
{
    ListCell *index_cell;
    Oid ii42_am_oid = get_am_oid("ii42", true);

    if (!OidIsValid(ii42_am_oid))
    {
        return false;
    }
    foreach(index_cell, relation->indexlist)
    {
        IndexOptInfo *index = lfirst_node(IndexOptInfo, index_cell);

        if (index->indexoid == index_oid && index->relam == ii42_am_oid)
        {
            Relation index_relation = index_open(
                index_oid,
                AccessShareLock
            );
            bool semantic = ii42_am_sae_enabled(index_relation);

            /*
             * The II42 root, not the heap relation, defines the searchable
             * corpus.  An allowed-TID query maps heap TIDs through that
             * root's document directory, so rows outside a partial index
             * predicate are discarded by the same scorer used by the
             * explicit-hit API.  Requiring predOK here would instead force
             * applications to repeat an index visibility predicate in every
             * natural search query.
             */

            index_close(index_relation, AccessShareLock);
            return semantic;
        }
    }
    return false;
}

static bool
ii42_marker_arguments_supported(FuncExpr *marker)
{
    ListCell *argument_cell;
    int argument_number = 0;

    foreach(argument_cell, marker->args)
    {
        Node *argument = lfirst(argument_cell);

        if (argument_number > 0 &&
            (contain_var_clause(argument) ||
             contain_volatile_functions(argument)))
        {
            return false;
        }
        argument_number++;
    }
    return true;
}

static bool
ii42_query_shape_supported(
    PlannerInfo *root,
    Index range_table_index,
    FuncExpr *marker
)
{
    Query *query = root->parse;
    Node *from_item;

    if (list_length(query->sortClause) != 1 ||
        query->limitOption != LIMIT_OPTION_COUNT ||
        query->hasAggs ||
        query->hasWindowFuncs ||
        query->hasTargetSRFs ||
        query->hasSubLinks ||
        query->hasDistinctOn ||
        query->hasRecursive ||
        query->hasModifyingCTE ||
        query->hasForUpdate ||
        query->hasRowSecurity ||
        query->hasGroupRTE ||
        query->cteList != NIL ||
        query->groupClause != NIL ||
        query->groupingSets != NIL ||
        query->havingQual != NULL ||
        query->windowClause != NIL ||
        query->distinctClause != NIL ||
        query->rowMarks != NIL ||
        query->setOperations != NULL ||
        query->jointree == NULL ||
        list_length(query->jointree->fromlist) != 1 ||
        bms_num_members(root->all_baserels) != 1 ||
        !bms_is_member(range_table_index, root->all_baserels) ||
        !ii42_marker_arguments_supported(marker))
    {
        return false;
    }
    from_item = linitial(query->jointree->fromlist);
    return IsA(from_item, RangeTblRef) &&
        castNode(RangeTblRef, from_item)->rtindex == range_table_index;
}

static Path *
ii42_cheapest_unparameterized_path(RelOptInfo *relation)
{
    Path *cheapest = NULL;
    ListCell *path_cell;

    foreach(path_cell, relation->pathlist)
    {
        Path *candidate = lfirst_node(Path, path_cell);
        Path *tid_source = candidate;

        while (IsA(tid_source, ProjectionPath))
        {
            tid_source = castNode(ProjectionPath, tid_source)->subpath;
        }
        if (candidate->param_info != NULL ||
            tid_source->pathtype == T_IndexOnlyScan)
        {
            continue;
        }
        if (cheapest == NULL ||
            compare_path_costs(candidate, cheapest, TOTAL_COST) < 0)
        {
            cheapest = candidate;
        }
    }
    return cheapest;
}

static Path *
ii42_build_filter_tid_path(
    PlannerInfo *root,
    RelOptInfo *relation,
    Index range_table_index
)
{
    Path *source_path;
    Path *filter_tid_path;
    PathTarget *target;
    Var *tid;

    if (relation->baserestrictinfo == NIL)
    {
        return NULL;
    }
    source_path = ii42_cheapest_unparameterized_path(relation);
    if (source_path == NULL)
    {
        return NULL;
    }
    tid = makeVar(
        range_table_index,
        SelfItemPointerAttributeNumber,
        TIDOID,
        -1,
        InvalidOid,
        0
    );
    target = create_empty_pathtarget();
    add_column_to_pathtarget(target, (Expr *) tid, 0);
    filter_tid_path = (Path *) create_projection_path(
        root,
        relation,
        source_path,
        target
    );
    return filter_tid_path;
}

static bool
ii42_planner_filter_is_rank_first_safe(List *restrictions)
{
    ListCell *restriction_cell;

    foreach(restriction_cell, restrictions)
    {
        RestrictInfo *restriction = lfirst_node(
            RestrictInfo,
            restriction_cell
        );

        if (contain_volatile_functions((Node *) restriction->clause))
        {
            return false;
        }
    }
    return restrictions != NIL;
}

static void
ii42_create_upper_paths(
    PlannerInfo *root,
    UpperRelationKind stage,
    RelOptInfo *input_relation,
    RelOptInfo *output_relation,
    void *extra
)
{
    ii42_planner_marker marker;
    RelOptInfo *relation;
    RangeTblEntry *range_table_entry;
    CustomPath *path;
    Path *filter_tid_path;
    Index range_table_index;

    if (ii42_previous_upper_paths_hook != NULL)
    {
        ii42_previous_upper_paths_hook(
            root,
            stage,
            input_relation,
            output_relation,
            extra
        );
    }
    if (!ii42_enable_planner_native ||
        stage != UPPERREL_ORDERED ||
        root->parse->commandType != CMD_SELECT ||
        root->parse->limitCount == NULL ||
        root->parse->limitOffset != NULL ||
        bms_num_members(root->all_baserels) != 1 ||
        root->upper_targets[UPPERREL_ORDERED] == NULL)
    {
        return;
    }
    range_table_index = bms_singleton_member(root->all_baserels);
    if (range_table_index <= 0 ||
        range_table_index >= root->simple_rel_array_size)
    {
        return;
    }
    relation = root->simple_rel_array[range_table_index];
    range_table_entry = planner_rt_fetch(range_table_index, root);
    if (relation == NULL ||
        input_relation != relation ||
        range_table_entry->rtekind != RTE_RELATION ||
        relation->reloptkind != RELOPT_BASEREL ||
        range_table_entry->securityQuals != NIL ||
        !ii42_extract_rank_marker(root, &marker) ||
        !ii42_query_shape_supported(root, range_table_index, marker.function) ||
        !ii42_relation_owns_index(relation, marker.index_oid))
    {
        return;
    }
    filter_tid_path = ii42_build_filter_tid_path(
        root,
        relation,
        range_table_index
    );
    if (relation->baserestrictinfo != NIL && filter_tid_path == NULL)
    {
        return;
    }

    path = makeNode(CustomPath);
    path->path.pathtype = T_CustomScan;
    path->path.parent = output_relation;
    path->path.pathtarget = root->upper_targets[UPPERREL_ORDERED];
    path->path.param_info = NULL;
    path->path.parallel_aware = false;
    path->path.parallel_safe = false;
    path->path.parallel_workers = 0;
    path->path.rows = Max(1.0, Min(relation->rows, 100.0));
    path->path.disabled_nodes = 0;
    path->path.startup_cost = 1.0 +
        (filter_tid_path == NULL ? 0.0 : filter_tid_path->startup_cost);
    path->path.total_cost = 1.0 + path->path.rows * cpu_tuple_cost +
        (filter_tid_path == NULL ? 0.0 : filter_tid_path->total_cost);
    path->path.pathkeys = root->sort_pathkeys;
    path->flags = CUSTOMPATH_SUPPORT_PROJECTION;
    path->custom_paths = filter_tid_path == NULL
        ? NIL
        : list_make1(filter_tid_path);
    path->custom_restrictinfo = list_copy(relation->baserestrictinfo);
    path->custom_private = list_make5(
        makeConst(
            OIDOID,
            -1,
            InvalidOid,
            sizeof(Oid),
            ObjectIdGetDatum(marker.index_oid),
            false,
            true
        ),
        makeConst(
            OIDOID,
            -1,
            InvalidOid,
            sizeof(Oid),
            ObjectIdGetDatum(range_table_entry->relid),
            false,
            true
        ),
        makeConst(
            INT4OID,
            -1,
            InvalidOid,
            sizeof(int32),
            Int32GetDatum((int32) range_table_index),
            false,
            true
        ),
        copyObject(marker.function),
        copyObject(root->parse->limitCount)
    );
    path->custom_private = lappend(
        path->custom_private,
        makeConst(
            FLOAT8OID,
            -1,
            InvalidOid,
            sizeof(float8),
            Float8GetDatum(
                ii42_planner_filter_is_rank_first_safe(
                    relation->baserestrictinfo
                )
                    ? relation->rows
                    : -1.0
            ),
            false,
            FLOAT8PASSBYVAL
        )
    );
    path->custom_private = lappend(
        path->custom_private,
        makeConst(
            FLOAT8OID,
            -1,
            InvalidOid,
            sizeof(float8),
            Float8GetDatum(
                filter_tid_path == NULL
                    ? -1.0
                    : filter_tid_path->total_cost
            ),
            false,
            FLOAT8PASSBYVAL
        )
    );
    path->custom_private = lappend(
        path->custom_private,
        makeConst(
            FLOAT8OID,
            -1,
            InvalidOid,
            sizeof(float8),
            Float8GetDatum(relation->tuples),
            false,
            FLOAT8PASSBYVAL
        )
    );
    path->methods = &ii42_custom_path_methods;
    add_path(output_relation, &path->path);
}

static List *
ii42_build_custom_scan_tuple_list(
    Oid relation_oid,
    Index scan_relation_id,
    FuncExpr *marker,
    AttrNumber *ctid_attribute_out,
    AttrNumber *tableoid_attribute_out,
    AttrNumber *score_attribute_out
)
{
    Relation relation;
    TupleDesc descriptor;
    List *target_list = NIL;
    AttrNumber attribute_number;

    relation = table_open(relation_oid, NoLock);
    descriptor = RelationGetDescr(relation);
    for (attribute_number = 1;
         attribute_number <= descriptor->natts;
         attribute_number++)
    {
        Form_pg_attribute attribute = TupleDescAttr(
            descriptor,
            attribute_number - 1
        );
        Oid attribute_type = attribute->attisdropped
            ? TEXTOID
            : attribute->atttypid;
        int32 attribute_typmod = attribute->attisdropped
            ? -1
            : attribute->atttypmod;
        Oid attribute_collation = attribute->attisdropped
            ? InvalidOid
            : attribute->attcollation;

        target_list = lappend(
            target_list,
            makeTargetEntry(
                (Expr *) makeVar(
                    scan_relation_id,
                    attribute_number,
                    attribute_type,
                    attribute_typmod,
                    attribute_collation,
                    0
                ),
                attribute_number,
                pstrdup(NameStr(attribute->attname)),
                false
            )
        );
    }
    *ctid_attribute_out = descriptor->natts + 1;
    target_list = lappend(
        target_list,
        makeTargetEntry(
            (Expr *) makeVar(
                scan_relation_id,
                SelfItemPointerAttributeNumber,
                TIDOID,
                -1,
                InvalidOid,
                0
            ),
            *ctid_attribute_out,
            pstrdup("ctid"),
            false
        )
    );
    *tableoid_attribute_out = descriptor->natts + 2;
    target_list = lappend(
        target_list,
        makeTargetEntry(
            (Expr *) makeVar(
                scan_relation_id,
                TableOidAttributeNumber,
                OIDOID,
                -1,
                InvalidOid,
                0
            ),
            *tableoid_attribute_out,
            pstrdup("tableoid"),
            false
        )
    );
    *score_attribute_out = descriptor->natts + 3;
    target_list = lappend(
        target_list,
        makeTargetEntry(
            (Expr *) copyObject(marker),
            *score_attribute_out,
            pstrdup("ii42_score"),
            false
        )
    );
    table_close(relation, NoLock);
    return target_list;
}

static Plan *
ii42_plan_custom_path(
    PlannerInfo *root,
    RelOptInfo *relation,
    CustomPath *best_path,
    List *target_list,
    List *clauses,
    List *custom_plans
)
{
    CustomScan *scan = makeNode(CustomScan);
    FuncExpr *marker = castNode(
        FuncExpr,
        list_nth(best_path->custom_private, 3)
    );
    Node *query_expression = copyObject(lsecond(marker->args));
    Node *field_names_expression;
    Node *field_weights_expression;
    Node *limit_expression = copyObject(
        list_nth(best_path->custom_private, 4)
    );
    List *filter_quals = extract_actual_clauses(
        best_path->custom_restrictinfo,
        false
    );
    Const *relation_oid_constant = castNode(
        Const,
        lsecond(best_path->custom_private)
    );
    Const *index_oid_constant = castNode(
        Const,
        linitial(best_path->custom_private)
    );
    Const *scan_relation_id_constant = castNode(
        Const,
        list_nth(best_path->custom_private, 2)
    );
    Const *estimated_filter_rows_constant = castNode(
        Const,
        list_nth(best_path->custom_private, 5)
    );
    Const *estimated_filter_cost_constant = castNode(
        Const,
        list_nth(best_path->custom_private, 6)
    );
    Const *estimated_relation_rows_constant = castNode(
        Const,
        list_nth(best_path->custom_private, 7)
    );
    Oid index_oid = DatumGetObjectId(index_oid_constant->constvalue);
    Index scan_relation_id = (Index) DatumGetInt32(
        scan_relation_id_constant->constvalue
    );
    AttrNumber ctid_attribute;
    AttrNumber tableoid_attribute;
    AttrNumber score_attribute;

    (void) relation;
    (void) clauses;
    if (list_length(marker->args) == 4)
    {
        field_names_expression = copyObject(list_nth(marker->args, 2));
        field_weights_expression = copyObject(list_nth(marker->args, 3));
    }
    else
    {
        field_names_expression = (Node *) makeNullConst(
            TEXTARRAYOID,
            -1,
            InvalidOid
        );
        field_weights_expression = (Node *) makeNullConst(
            FLOAT4ARRAYOID,
            -1,
            InvalidOid
        );
    }
    scan->custom_scan_tlist = ii42_build_custom_scan_tuple_list(
        DatumGetObjectId(relation_oid_constant->constvalue),
        scan_relation_id,
        marker,
        &ctid_attribute,
        &tableoid_attribute,
        &score_attribute
    );
    scan->scan.plan.targetlist = copyObject(target_list);
    /*
     * Keep the relation predicate in PostgreSQL's standard qual pipeline.
     * Returned rows retain PostgreSQL's normal executor recheck semantics.
     */
    scan->scan.plan.qual = copyObject(filter_quals);
    scan->scan.scanrelid = scan_relation_id;
    scan->flags = best_path->flags;
    scan->custom_plans = custom_plans;
    scan->custom_exprs = list_make4(
        query_expression,
        field_names_expression,
        field_weights_expression,
        limit_expression
    );
    scan->custom_private = list_make5(
        copyObject(linitial(best_path->custom_private)),
        copyObject(lsecond(best_path->custom_private)),
        copyObject(estimated_filter_rows_constant),
        copyObject(estimated_relation_rows_constant),
        copyObject(estimated_filter_cost_constant)
    );
    if (!list_member_oid(root->glob->relationOids, index_oid))
    {
        root->glob->relationOids = lappend_oid(
            root->glob->relationOids,
            index_oid
        );
    }
    scan->methods = &ii42_custom_scan_methods;
    return &scan->scan.plan;
}

static Node *
ii42_create_custom_scan_state(CustomScan *scan)
{
    ii42_planner_state *state = palloc0(sizeof(*state));

    (void) scan;
    NodeSetTag(state, T_CustomScanState);
    state->custom.methods = &ii42_custom_exec_methods;
    return (Node *) state;
}

static int32
ii42_planner_limit_value(Datum value, Oid value_type)
{
    int64 limit;

    if (value_type == INT8OID)
    {
        limit = DatumGetInt64(value);
    }
    else if (value_type == INT4OID)
    {
        limit = DatumGetInt32(value);
    }
    else
    {
        ereport(
            ERROR,
            (errmsg("ii42 planner LIMIT must be int4 or int8"))
        );
    }
    if (limit < 0 || limit > INT_MAX)
    {
        ereport(
            ERROR,
            (errmsg("ii42 planner LIMIT must be between 0 and %d", INT_MAX))
        );
    }
    return (int32) limit;
}

static int32
ii42_planner_rank_first_limit(
    const ii42_planner_state *state,
    int32 requested_limit
)
{
    double selectivity;
    double candidate_estimate;
    uint64 candidate_limit;
    uint64 minimum_limit;

    if (state->filter_plan == NULL || requested_limit <= 0 ||
        !isfinite(state->estimated_filter_rows) ||
        !isfinite(state->estimated_relation_rows) ||
        state->estimated_filter_rows <=
            II42_PLANNER_RANK_FIRST_MIN_FILTER_ROWS ||
        !isfinite(state->estimated_filter_cost) ||
        state->estimated_filter_cost <=
            II42_PLANNER_RANK_FIRST_MIN_FILTER_COST ||
        state->estimated_relation_rows <= 0.0 ||
        state->estimated_filter_rows > state->estimated_relation_rows)
    {
        return 0;
    }
    selectivity = state->estimated_filter_rows /
        state->estimated_relation_rows;
    if (selectivity <= 0.0 || selectivity > 1.0)
    {
        return 0;
    }
    candidate_estimate =
        ((double) requested_limit / selectivity) *
        II42_PLANNER_RANK_FIRST_SAFETY_FACTOR;
    minimum_limit = (uint64) requested_limit *
        II42_PLANNER_RANK_FIRST_MIN_MULTIPLIER;
    if (!isfinite(candidate_estimate) ||
        candidate_estimate > II42_PLANNER_RANK_FIRST_MAX_K)
    {
        return 0;
    }
    candidate_limit = (uint64) candidate_estimate;
    if ((double) candidate_limit < candidate_estimate)
    {
        candidate_limit++;
    }
    candidate_limit = Max(candidate_limit, minimum_limit);
    if (candidate_limit > II42_PLANNER_RANK_FIRST_MAX_K ||
        candidate_limit <= (uint64) requested_limit)
    {
        return 0;
    }
    return (int32) candidate_limit;
}

static bool
ii42_planner_store_hit(
    ii42_planner_state *state,
    const ItemPointer tid,
    float score
)
{
    TupleTableSlot *slot = state->custom.ss.ss_ScanTupleSlot;
    int relation_attribute_count =
        RelationGetDescr(state->custom.ss.ss_currentRelation)->natts;

    ExecClearTuple(state->heap_slot);
    if (!table_tuple_fetch_row_version(
            state->custom.ss.ss_currentRelation,
            tid,
            state->custom.ss.ps.state->es_snapshot,
            state->heap_slot
        ))
    {
        return false;
    }
    slot_getallattrs(state->heap_slot);
    ExecClearTuple(slot);
    for (int attribute = 0;
         attribute < relation_attribute_count;
         attribute++)
    {
        slot->tts_values[attribute] = state->heap_slot->tts_values[attribute];
        slot->tts_isnull[attribute] =
            state->heap_slot->tts_isnull[attribute];
    }
    slot->tts_values[relation_attribute_count] = ItemPointerGetDatum(tid);
    slot->tts_isnull[relation_attribute_count] = false;
    slot->tts_values[relation_attribute_count + 1] =
        ObjectIdGetDatum(state->heap_slot->tts_tableOid);
    slot->tts_isnull[relation_attribute_count + 1] = false;
    slot->tts_values[relation_attribute_count + 2] = Float4GetDatum(score);
    slot->tts_isnull[relation_attribute_count + 2] = false;
    slot->tts_tid = state->heap_slot->tts_tid;
    slot->tts_tableOid = state->heap_slot->tts_tableOid;
    ExecStoreVirtualTuple(slot);
    return true;
}

static size_t
ii42_planner_filter_candidate_hits(
    ii42_planner_state *state,
    ii42_am_query_hits *hits
)
{
    ExprContext *expression_context = state->custom.ss.ps.ps_ExprContext;
    TupleTableSlot *slot = state->custom.ss.ss_ScanTupleSlot;
    size_t retained = 0;

    if (state->filter_qual == NULL)
    {
        return 0;
    }
    for (size_t rank = 0; rank < hits->len; rank++)
    {
        ResetExprContext(expression_context);
        if (!ii42_planner_store_hit(
                state,
                &hits->tids[rank],
                hits->scores[rank]
            ))
        {
            continue;
        }
        expression_context->ecxt_scantuple = slot;
        if (!ExecQual(state->filter_qual, expression_context))
        {
            continue;
        }
        hits->tids[retained] = hits->tids[rank];
        hits->scores[retained] = hits->scores[rank];
        retained++;
    }
    expression_context->ecxt_scantuple = NULL;
    ExecClearTuple(slot);
    ExecClearTuple(state->heap_slot);
    hits->len = retained;
    return retained;
}

static void
ii42_planner_collect_allowed_tid_keys(
    ii42_planner_state *state,
    uint64 **keys_out,
    size_t *tid_count_out
)
{
    MemoryContext old_context;
    uint64 *keys = NULL;
    size_t count = 0;
    size_t capacity = 0;
    TupleTableSlot *slot;

    *keys_out = NULL;
    *tid_count_out = 0;
    if (state->filter_plan == NULL)
    {
        return;
    }
    old_context = MemoryContextSwitchTo(
        state->custom.ss.ps.state->es_query_cxt
    );
    for (;;)
    {
        Datum tid_value;
        ItemPointer tid;
        bool is_null;

        slot = ExecProcNode(state->filter_plan);
        if (TupIsNull(slot))
        {
            break;
        }
        tid_value = slot_getattr(slot, 1, &is_null);
        if (is_null)
        {
            ereport(ERROR, (errmsg("ii42 filter path returned a NULL TID")));
        }
        tid = DatumGetItemPointer(tid_value);
        if (!ItemPointerIsValid(tid))
        {
            ereport(ERROR, (errmsg("ii42 filter path returned an invalid TID")));
        }
        if (count == capacity)
        {
            size_t next_capacity = capacity == 0 ? 1024 : capacity * 2;

            if (next_capacity < capacity ||
                next_capacity > MaxAllocSize / sizeof(*keys))
            {
                ereport(ERROR, (errmsg("ii42 filter result is too large")));
            }
            keys = keys == NULL
                ? palloc(sizeof(*keys) * next_capacity)
                : repalloc(keys, sizeof(*keys) * next_capacity);
            capacity = next_capacity;
        }
        keys[count++] = ii42_filter_tid_key(tid);
    }
    if (keys == NULL)
    {
        /* A non-NULL pointer distinguishes an empty filter from no filter. */
        keys = palloc(sizeof(*keys));
    }
    count = ii42_filter_sort_unique_tid_keys(keys, count);
    MemoryContextSwitchTo(old_context);
    *keys_out = keys;
    *tid_count_out = count;
}

static void
ii42_planner_load_hits(ii42_planner_state *state)
{
    ExprContext *expression_context = state->custom.ss.ps.ps_ExprContext;
    MemoryContext old_context;
    ii42_am_query_hits hits;
    bool query_is_null;
    bool field_names_is_null;
    bool field_weights_is_null;
    bool limit_is_null;
    Datum query_value;
    Datum field_names_value;
    Datum field_weights_value;
    Datum limit_value;
    text *query_text;
    ArrayType *field_names;
    ArrayType *field_weights;
    uint64 *allowed_tid_keys = NULL;
    uint64 *candidate_tid_keys = NULL;
    size_t allowed_tid_count = 0;
    size_t candidate_tid_count = 0;
    ii42_am_query_hits rescored_hits;
    int32 rank_first_limit;
    int32 limit;

    memset(&rescored_hits, 0, sizeof(rescored_hits));
    state->rank_first_attempted = false;
    state->rank_first_used = false;
    state->rank_first_fallback = false;
    state->rank_first_candidate_count = 0;
    state->rank_first_match_count = 0;
    state->custom.ss.ps.qual = state->filter_qual;
    limit_value = ExecEvalExprSwitchContext(
        state->limit_expression,
        expression_context,
        &limit_is_null
    );
    if (limit_is_null)
    {
        ereport(ERROR, (errmsg("ii42 planner LIMIT cannot be NULL")));
    }
    limit = ii42_planner_limit_value(
        limit_value,
        exprType((Node *) state->limit_expression->expr)
    );
    if (limit == 0)
    {
        state->allowed_tid_count = 0;
        state->hit_count = 0;
        state->next_hit = 0;
        return;
    }
    query_value = ExecEvalExprSwitchContext(
        state->query_expression,
        expression_context,
        &query_is_null
    );
    field_names_value = ExecEvalExprSwitchContext(
        state->field_names_expression,
        expression_context,
        &field_names_is_null
    );
    field_weights_value = ExecEvalExprSwitchContext(
        state->field_weights_expression,
        expression_context,
        &field_weights_is_null
    );
    if (query_is_null)
    {
        ereport(ERROR, (errmsg("ii42 planner query cannot be NULL")));
    }
    /*
     * Candidate qualification resets the per-tuple expression context.  Keep
     * independent copies of every query argument used by the later rescore or
     * exact fallback.
     */
    old_context = MemoryContextSwitchTo(
        state->custom.ss.ps.state->es_query_cxt
    );
    query_text = DatumGetTextPCopy(query_value);
    field_names = field_names_is_null
        ? NULL
        : DatumGetArrayTypePCopy(field_names_value);
    field_weights = field_weights_is_null
        ? NULL
        : DatumGetArrayTypePCopy(field_weights_value);
    MemoryContextSwitchTo(old_context);
    rank_first_limit = ii42_planner_rank_first_limit(state, limit);
    if (rank_first_limit > 0)
    {
        state->rank_first_attempted = true;
        ii42_am_query_text(
            state->index_oid,
            query_text,
            field_names,
            field_weights,
            NULL,
            0,
            rank_first_limit,
            state->custom.ss.ps.state->es_query_cxt,
            &hits
        );
        state->rank_first_candidate_count = (uint64) hits.len;
        state->rank_first_match_count = (uint64)
            ii42_planner_filter_candidate_hits(
                state,
                &hits
            );
        if (hits.len >= (size_t) limit)
        {
            candidate_tid_keys = palloc(
                hits.len * sizeof(*candidate_tid_keys)
            );
            for (size_t candidate = 0; candidate < hits.len; candidate++)
            {
                candidate_tid_keys[candidate] = ii42_filter_tid_key(
                    &hits.tids[candidate]
                );
            }
            candidate_tid_count = ii42_filter_sort_unique_tid_keys(
                candidate_tid_keys,
                hits.len
            );
            ii42_am_query_text(
                state->index_oid,
                query_text,
                field_names,
                field_weights,
                candidate_tid_keys,
                candidate_tid_count,
                limit,
                state->custom.ss.ps.state->es_query_cxt,
                &rescored_hits
            );
            pfree(candidate_tid_keys);
            candidate_tid_keys = NULL;
            if (rescored_hits.len >= (size_t) limit)
            {
                state->rank_first_used = true;
                state->custom.ss.ps.qual = NULL;
                state->hit_count = rescored_hits.len;
                state->tids = rescored_hits.tids;
                state->scores = rescored_hits.scores;
                state->next_hit = 0;
                if (hits.tids != NULL)
                {
                    pfree(hits.tids);
                }
                if (hits.scores != NULL)
                {
                    pfree(hits.scores);
                }
                pfree(query_text);
                if (field_names != NULL)
                {
                    pfree(field_names);
                }
                if (field_weights != NULL)
                {
                    pfree(field_weights);
                }
                return;
            }
            if (rescored_hits.tids != NULL)
            {
                pfree(rescored_hits.tids);
            }
            if (rescored_hits.scores != NULL)
            {
                pfree(rescored_hits.scores);
            }
            memset(&rescored_hits, 0, sizeof(rescored_hits));
        }
        state->rank_first_fallback = true;
        if (hits.tids != NULL)
        {
            pfree(hits.tids);
        }
        if (hits.scores != NULL)
        {
            pfree(hits.scores);
        }
        memset(&hits, 0, sizeof(hits));
    }
    ii42_planner_collect_allowed_tid_keys(
        state,
        &allowed_tid_keys,
        &allowed_tid_count
    );
    state->allowed_tid_count = (uint64) allowed_tid_count;
    ii42_am_query_text(
        state->index_oid,
        query_text,
        field_names,
        field_weights,
        state->filter_plan == NULL ? NULL : allowed_tid_keys,
        allowed_tid_count,
        limit,
        state->custom.ss.ps.state->es_query_cxt,
        &hits
    );
    if (allowed_tid_keys != NULL)
    {
        pfree(allowed_tid_keys);
    }
    state->hit_count = hits.len;
    state->tids = hits.tids;
    state->scores = hits.scores;
    state->next_hit = 0;
    pfree(query_text);
    if (field_names != NULL)
    {
        pfree(field_names);
    }
    if (field_weights != NULL)
    {
        pfree(field_weights);
    }
}

static void
ii42_begin_custom_scan(
    CustomScanState *state,
    EState *estate,
    int flags
)
{
    ii42_planner_state *planner_state = (ii42_planner_state *) state;
    CustomScan *scan = castNode(CustomScan, state->ss.ps.plan);
    Const *index_oid_constant = linitial_node(
        Const,
        scan->custom_private
    );
    Const *relation_oid_constant = lsecond_node(
        Const,
        scan->custom_private
    );
    Const *estimated_filter_rows_constant = list_nth_node(
        Const,
        scan->custom_private,
        2
    );
    Const *estimated_relation_rows_constant = list_nth_node(
        Const,
        scan->custom_private,
        3
    );
    Const *estimated_filter_cost_constant = list_nth_node(
        Const,
        scan->custom_private,
        4
    );
    (void) flags;
    planner_state->explain_only = (flags & EXEC_FLAG_EXPLAIN_ONLY) != 0;
    planner_state->index_oid = DatumGetObjectId(
        index_oid_constant->constvalue
    );
    planner_state->relation_oid = DatumGetObjectId(
        relation_oid_constant->constvalue
    );
    planner_state->estimated_filter_rows = DatumGetFloat8(
        estimated_filter_rows_constant->constvalue
    );
    planner_state->estimated_relation_rows = DatumGetFloat8(
        estimated_relation_rows_constant->constvalue
    );
    planner_state->estimated_filter_cost = DatumGetFloat8(
        estimated_filter_cost_constant->constvalue
    );
    planner_state->query_expression = ExecInitExpr(
        linitial_node(Expr, scan->custom_exprs),
        &state->ss.ps
    );
    planner_state->field_names_expression = ExecInitExpr(
        list_nth_node(Expr, scan->custom_exprs, 1),
        &state->ss.ps
    );
    planner_state->field_weights_expression = ExecInitExpr(
        list_nth_node(Expr, scan->custom_exprs, 2),
        &state->ss.ps
    );
    planner_state->limit_expression = ExecInitExpr(
        list_nth_node(Expr, scan->custom_exprs, 3),
        &state->ss.ps
    );
    if (scan->custom_plans != NIL)
    {
        ListCell *plan_cell;

        foreach(plan_cell, scan->custom_plans)
        {
            PlanState *child = ExecInitNode(
                lfirst_node(Plan, plan_cell),
                estate,
                flags
            );

            state->custom_ps = lappend(state->custom_ps, child);
        }
        planner_state->filter_plan = linitial_node(
            PlanState,
            state->custom_ps
        );
    }
    planner_state->heap_slot = ExecInitExtraTupleSlot(
        estate,
        RelationGetDescr(state->ss.ss_currentRelation),
        table_slot_callbacks(state->ss.ss_currentRelation)
    );
    planner_state->filter_qual = state->ss.ps.qual;
    if (!planner_state->explain_only)
    {
        ii42_planner_load_hits(planner_state);
    }
}

static TupleTableSlot *
ii42_exec_custom_scan(CustomScanState *state)
{
    return ExecScan(
        &state->ss,
        ii42_custom_scan_next,
        ii42_custom_scan_recheck
    );
}

static TupleTableSlot *
ii42_custom_scan_next(ScanState *scan_state)
{
    ii42_planner_state *state = (ii42_planner_state *) scan_state;
    TupleTableSlot *slot = scan_state->ss_ScanTupleSlot;

    while (state->next_hit < state->hit_count)
    {
        uint64 hit = state->next_hit++;

        if (!ii42_planner_store_hit(
                state,
                &state->tids[hit],
                state->scores[hit]
            ))
        {
            continue;
        }
        return slot;
    }
    return ExecClearTuple(slot);
}

static bool
ii42_custom_scan_recheck(ScanState *state, TupleTableSlot *slot)
{
    (void) state;
    (void) slot;
    return true;
}

static void
ii42_end_custom_scan(CustomScanState *state)
{
    ii42_planner_state *planner_state = (ii42_planner_state *) state;
    ListCell *plan_state_cell;

    if (planner_state->tids != NULL)
    {
        pfree(planner_state->tids);
    }
    if (planner_state->scores != NULL)
    {
        pfree(planner_state->scores);
    }
    planner_state->tids = NULL;
    planner_state->scores = NULL;
    planner_state->hit_count = 0;
    planner_state->next_hit = 0;
    planner_state->allowed_tid_count = 0;
    foreach(plan_state_cell, state->custom_ps)
    {
        ExecEndNode(lfirst_node(PlanState, plan_state_cell));
    }
    planner_state->filter_plan = NULL;
    state->custom_ps = NIL;
}

static void
ii42_rescan_custom_scan(CustomScanState *state)
{
    ii42_planner_state *planner_state = (ii42_planner_state *) state;
    ListCell *plan_state_cell;

    if (planner_state->tids != NULL)
    {
        pfree(planner_state->tids);
    }
    if (planner_state->scores != NULL)
    {
        pfree(planner_state->scores);
    }
    planner_state->tids = NULL;
    planner_state->scores = NULL;
    planner_state->hit_count = 0;
    planner_state->next_hit = 0;
    planner_state->allowed_tid_count = 0;
    foreach(plan_state_cell, state->custom_ps)
    {
        ExecReScan(lfirst_node(PlanState, plan_state_cell));
    }
    ii42_planner_load_hits(planner_state);
}

static void
ii42_explain_custom_scan(
    CustomScanState *state,
    List *ancestors,
    ExplainState *explain_state
)
{
    ii42_planner_state *planner_state = (ii42_planner_state *) state;
    char *index_name = get_rel_name(planner_state->index_oid);

    (void) ancestors;
    ExplainPropertyText(
        "II42 Index",
        index_name == NULL ? "<dropped>" : index_name,
        explain_state
    );
    ExplainPropertyBool(
        "Filtered",
        planner_state->filter_plan != NULL,
        explain_state
    );
    ExplainPropertyBool(
        "Candidate First Eligible",
        planner_state->filter_plan != NULL &&
            isfinite(planner_state->estimated_filter_rows) &&
            isfinite(planner_state->estimated_relation_rows) &&
            planner_state->estimated_filter_rows >
                II42_PLANNER_RANK_FIRST_MIN_FILTER_ROWS &&
            isfinite(planner_state->estimated_filter_cost) &&
            planner_state->estimated_filter_cost >
                II42_PLANNER_RANK_FIRST_MIN_FILTER_COST &&
            planner_state->estimated_relation_rows > 0.0,
        explain_state
    );
    if (explain_state->analyze)
    {
        ExplainPropertyUInteger(
            "Allowed TIDs",
            NULL,
            planner_state->allowed_tid_count,
            explain_state
        );
        ExplainPropertyUInteger(
            "Ranked Hits",
            NULL,
            planner_state->hit_count,
            explain_state
        );
        ExplainPropertyUInteger(
            "Candidate Prefix Probes",
            NULL,
            planner_state->rank_first_attempted ? 1 : 0,
            explain_state
        );
        ExplainPropertyUInteger(
            "Candidate Prefix Documents",
            NULL,
            planner_state->rank_first_candidate_count,
            explain_state
        );
        ExplainPropertyUInteger(
            "Candidate Prefix Matches",
            NULL,
            planner_state->rank_first_match_count,
            explain_state
        );
        ExplainPropertyBool(
            "Candidate Prefix Complete",
            planner_state->rank_first_used,
            explain_state
        );
        ExplainPropertyBool(
            "Candidate Prefix Fallback",
            planner_state->rank_first_fallback,
            explain_state
        );
    }
    if (index_name != NULL)
    {
        pfree(index_name);
    }
}

PG_FUNCTION_INFO_V1(ii42_query_marker);
Datum
ii42_query_marker(PG_FUNCTION_ARGS)
{
    ereport(
        ERROR,
        (
            errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
            errmsg(
                "scalar ii42_query requires the planner-native II42 path"
            ),
            errhint(
                "Use a k-bearing ii42_query overload for explicit hits, "
                "or use a supported natural SQL query shape."
            )
        )
    );
    PG_RETURN_NULL();
}

void
ii42_planner_init(void)
{
    if (ii42_planner_initialized)
    {
        return;
    }
    DefineCustomBoolVariable(
        "ii42.enable_planner_native",
        "Enables planner-native II42 ranked scans.",
        NULL,
        &ii42_enable_planner_native,
        true,
        PGC_USERSET,
        0,
        NULL,
        NULL,
        NULL
    );
    RegisterCustomScanMethods(&ii42_custom_scan_methods);
    ii42_previous_upper_paths_hook = create_upper_paths_hook;
    create_upper_paths_hook = ii42_create_upper_paths;
    ii42_planner_initialized = true;
}

void
ii42_planner_fini(void)
{
    if (!ii42_planner_initialized)
    {
        return;
    }
    if (create_upper_paths_hook == ii42_create_upper_paths)
    {
        create_upper_paths_hook = ii42_previous_upper_paths_hook;
    }
    ii42_planner_initialized = false;
}
