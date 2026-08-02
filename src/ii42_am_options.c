#include "postgres.h"

#include <float.h>

#include "access/reloptions.h"
#include "commands/defrem.h"
#include "storage/lockdefs.h"

#include "ii42_am_options.h"
#include "ii42_core.h"

static relopt_kind ii42_relopt_kind = RELOPT_KIND_LOCAL;
static bool ii42_relopts_initialized = false;

static const relopt_enum_elt_def ii42_method_members[] = {
    {"robertson", II42_METHOD_ROBERTSON},
    {"lucene", II42_METHOD_LUCENE},
    {"atire", II42_METHOD_ATIRE},
    {"bm25l", II42_METHOD_BM25L},
    {"bm25+", II42_METHOD_BM25PLUS},
    {NULL, 0}
};

static const relopt_enum_elt_def ii42_consistency_members[] = {
    {"realtime", II42_AM_CONSISTENCY_REALTIME},
    {"eventual", II42_AM_CONSISTENCY_EVENTUAL},
    {"manual", II42_AM_CONSISTENCY_MANUAL},
    {NULL, 0}
};

static const relopt_parse_elt ii42_relopt_elems[] = {
    {"method", RELOPT_TYPE_ENUM, offsetof(ii42_am_options, method)},
    {"idf_method", RELOPT_TYPE_ENUM, offsetof(ii42_am_options, idf_method)},
    {
        "consistency",
        RELOPT_TYPE_ENUM,
        offsetof(ii42_am_options, consistency)
    },
    {
        "auto_preload",
        RELOPT_TYPE_INT,
        offsetof(ii42_am_options, auto_preload)
    },
    {"k1", RELOPT_TYPE_REAL, offsetof(ii42_am_options, k1)},
    {"b", RELOPT_TYPE_REAL, offsetof(ii42_am_options, b)},
    {"delta", RELOPT_TYPE_REAL, offsetof(ii42_am_options, delta)},
    {
        "create_empty_token",
        RELOPT_TYPE_BOOL,
        offsetof(ii42_am_options, create_empty_token)
    },
    {
        "sae",
        RELOPT_TYPE_BOOL,
        offsetof(ii42_am_options, sae)
    },
    {
        "text_lowercase",
        RELOPT_TYPE_BOOL,
        offsetof(ii42_am_options, text_lowercase)
    },
    {
        "text_stem_english",
        RELOPT_TYPE_BOOL,
        offsetof(ii42_am_options, text_stem_english)
    },
    {
        "text_fold_diacritics",
        RELOPT_TYPE_BOOL,
        offsetof(ii42_am_options, text_fold_diacritics)
    },
    {
        "field_aware",
        RELOPT_TYPE_BOOL,
        offsetof(ii42_am_options, field_aware)
    },
    {
        "text_stopwords",
        RELOPT_TYPE_STRING,
        offsetof(ii42_am_options, text_stopwords)
    },
    {
        "model",
        RELOPT_TYPE_STRING,
        offsetof(ii42_am_options, model)
    },
    {
        "model_path",
        RELOPT_TYPE_STRING,
        offsetof(ii42_am_options, model_path)
    },
    {
        "atom_space",
        RELOPT_TYPE_STRING,
        offsetof(ii42_am_options, atom_space)
    },
    {
        "scoring_profile",
        RELOPT_TYPE_STRING,
        offsetof(ii42_am_options, scoring_profile)
    }
};

static bool
ii42_am_reloptions_have_name(List *reloption_defs, const char *name)
{
    ListCell *cell;

    foreach (cell, reloption_defs)
    {
        DefElem *defel = (DefElem *) lfirst(cell);

        if (defel != NULL &&
            defel->defname != NULL &&
            strcmp(defel->defname, name) == 0)
        {
            return true;
        }
    }
    return false;
}

static void
ii42_am_validate_policy_reloptions(
    Datum reloptions,
    const ii42_am_options *options
)
{
    List *reloption_defs;
    static const char *sae_option_names[] = {
        "model",
        "model_path",
        "atom_space",
        "scoring_profile"
    };
    static const char *bm25_option_names[] = {
        "method",
        "idf_method",
        "k1",
        "b",
        "delta",
        "create_empty_token",
        "text_lowercase",
        "text_stopwords",
        "text_stem_english",
        "text_fold_diacritics",
        "field_aware"
    };
    bool sae_is_explicit;
    bool has_sae_options = false;
    int i;

    if (DatumGetPointer(reloptions) == NULL || options == NULL)
    {
        return;
    }

    reloption_defs = untransformRelOptions(reloptions);
    sae_is_explicit = ii42_am_reloptions_have_name(reloption_defs, "sae");
    for (i = 0; i < lengthof(sae_option_names); i++)
    {
        if (ii42_am_reloptions_have_name(
                reloption_defs,
                sae_option_names[i]
            ))
        {
            has_sae_options = true;
            break;
        }
    }

    if (has_sae_options && (!sae_is_explicit || !options->sae))
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                errmsg(
                    "ii42 SAE options require reloption \"sae=true\""
                ),
                errhint(
                    "Remove the SAE options or explicitly set \"sae=true\"."
                )
            )
        );
    }
    if (options->sae)
    {
        if (options->consistency != II42_AM_CONSISTENCY_EVENTUAL)
        {
            ereport(
                ERROR,
                (
                    errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                    errmsg(
                        "ii42 SAE indexes require consistency = 'eventual'"
                    ),
                    errdetail(
                        "Foreground SAE writes publish lexical evidence "
                        "without document inference; semantic completion is "
                        "owned by background maintenance."
                    ),
                    errhint(
                        "Omit consistency or set consistency = 'eventual'."
                    )
                )
            );
        }
        for (i = 0; i < lengthof(bm25_option_names); i++)
        {
            if (ii42_am_reloptions_have_name(
                    reloption_defs,
                    bm25_option_names[i]
                ))
            {
                ereport(
                    ERROR,
                    (
                        errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                        errmsg(
                            "ii42 reloption \"%s\" is not valid with "
                            "sae=true",
                            bm25_option_names[i]
                        ),
                        errhint(
                            "Configure semantic normalization and scoring "
                            "in the model checkout manifest."
                        )
                    )
                );
            }
        }
    }
    list_free_deep(reloption_defs);
}

static void
ii42_am_apply_reloption_defaults_and_flags(
    Datum reloptions,
    ii42_am_options *options
)
{
    List *reloption_defs;
    bool consistency_is_set;

    if (options == NULL)
    {
        return;
    }

    if (DatumGetPointer(reloptions) == NULL)
    {
        return;
    }

    reloption_defs = untransformRelOptions(reloptions);
    consistency_is_set = ii42_am_reloptions_have_name(
        reloption_defs,
        "consistency"
    );
    if (options->sae && !consistency_is_set)
    {
        options->consistency = II42_AM_CONSISTENCY_EVENTUAL;
    }
    list_free_deep(reloption_defs);
}

void
ii42_init_reloptions(void)
{
    if (ii42_relopts_initialized)
    {
        return;
    }

    ii42_relopt_kind = add_reloption_kind();
    add_enum_reloption(
        ii42_relopt_kind,
        "method",
        "BM25 variant used when building the index",
        (relopt_enum_elt_def *) ii42_method_members,
        II42_METHOD_LUCENE,
        NULL,
        AccessExclusiveLock
    );
    add_enum_reloption(
        ii42_relopt_kind,
        "idf_method",
        "BM25 IDF variant used when building the index",
        (relopt_enum_elt_def *) ii42_method_members,
        II42_METHOD_LUCENE,
        NULL,
        AccessExclusiveLock
    );
    add_enum_reloption(
        ii42_relopt_kind,
        "consistency",
        "Query consistency model for pending index maintenance",
        (relopt_enum_elt_def *) ii42_consistency_members,
        II42_AM_CONSISTENCY_REALTIME,
        NULL,
        AccessExclusiveLock
    );
    add_int_reloption(
        ii42_relopt_kind,
        "auto_preload",
        "Shared-preload auto warmup priority; zero disables auto preload",
        0,
        0,
        INT_MAX,
        AccessExclusiveLock
    );
    add_real_reloption(
        ii42_relopt_kind,
        "k1",
        "BM25 k1 parameter",
        1.5,
        0.0,
        FLT_MAX,
        AccessExclusiveLock
    );
    add_real_reloption(
        ii42_relopt_kind,
        "b",
        "BM25 b parameter",
        0.75,
        0.0,
        1.0,
        AccessExclusiveLock
    );
    add_real_reloption(
        ii42_relopt_kind,
        "delta",
        "BM25 delta parameter",
        0.5,
        0.0,
        FLT_MAX,
        AccessExclusiveLock
    );
    add_bool_reloption(
        ii42_relopt_kind,
        "create_empty_token",
        "Create an empty token for integer-token indexes",
        true,
        AccessExclusiveLock
    );
    add_bool_reloption(
        ii42_relopt_kind,
        "sae",
        "Enable the model-backed unified BM25+SAE index contract",
        false,
        AccessExclusiveLock
    );
    add_bool_reloption(
        ii42_relopt_kind,
        "text_lowercase",
        "Lowercase raw text/varchar inputs before token indexing",
        true,
        AccessExclusiveLock
    );
    add_bool_reloption(
        ii42_relopt_kind,
        "text_stem_english",
        "Apply English Porter stemming to raw text/varchar inputs",
        false,
        AccessExclusiveLock
    );
    add_bool_reloption(
        ii42_relopt_kind,
        "text_fold_diacritics",
        "Fold diacritics in raw text/varchar inputs before indexing",
        false,
        AccessExclusiveLock
    );
    add_bool_reloption(
        ii42_relopt_kind,
        "field_aware",
        "Preserve indexed column identity inside multicolumn text-like indexes",
        false,
        AccessExclusiveLock
    );
    add_string_reloption(
        ii42_relopt_kind,
        "text_stopwords",
        "Comma-separated stopwords for raw text/varchar inputs",
        NULL,
        NULL,
        AccessExclusiveLock
    );
    add_string_reloption(
        ii42_relopt_kind,
        "model",
        "Optional manifest model-id override for this SAE index",
        NULL,
        NULL,
        AccessExclusiveLock
    );
    add_string_reloption(
        ii42_relopt_kind,
        "model_path",
        "Optional server-local SAE checkout override for this index",
        NULL,
        NULL,
        AccessExclusiveLock
    );
    add_string_reloption(
        ii42_relopt_kind,
        "atom_space",
        "Optional manifest atom-space override for this SAE index",
        NULL,
        NULL,
        AccessExclusiveLock
    );
    add_string_reloption(
        ii42_relopt_kind,
        "scoring_profile",
        "Optional manifest scoring-profile override for this SAE index",
        NULL,
        NULL,
        AccessExclusiveLock
    );

    ii42_relopts_initialized = true;
}

bytea *
ii42_amoptions(Datum reloptions, bool validate)
{
    ii42_am_options *options;

    ii42_init_reloptions();
    options = (ii42_am_options *) build_reloptions(
        reloptions,
        validate,
        ii42_relopt_kind,
        sizeof(ii42_am_options),
        ii42_relopt_elems,
        lengthof(ii42_relopt_elems)
    );
    ii42_am_apply_reloption_defaults_and_flags(reloptions, options);
    if (validate && options != NULL)
    {
        ii42_am_validate_policy_reloptions(reloptions, options);
    }
    return (bytea *) options;
}
