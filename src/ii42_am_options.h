#ifndef II42_AM_OPTIONS_H
#define II42_AM_OPTIONS_H

#include "postgres.h"

typedef enum ii42_am_consistency
{
    II42_AM_CONSISTENCY_REALTIME = 0,
    II42_AM_CONSISTENCY_EVENTUAL,
    II42_AM_CONSISTENCY_MANUAL
} ii42_am_consistency;

typedef struct ii42_am_options
{
    int32 varlena_header_;
    int method;
    int idf_method;
    int consistency;
    int auto_preload;
    double k1;
    double b;
    double delta;
    bool create_empty_token;
    bool sae;
    bool text_lowercase;
    bool text_stem_english;
    bool text_fold_diacritics;
    bool field_aware;
    int text_stopwords;
    int model;
    int model_path;
    int atom_space;
    int scoring_profile;
} ii42_am_options;

void ii42_init_reloptions(void);
bytea *ii42_amoptions(Datum reloptions, bool validate);

#endif
