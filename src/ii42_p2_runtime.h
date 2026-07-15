#ifndef II42_P2_RUNTIME_H
#define II42_P2_RUNTIME_H

#include "postgres.h"

typedef struct Ii42P2TokenizedInput
{
    int64 *input_ids;
    int64 *attention_mask;
    int32 token_count;
    int64 shape[2];
} Ii42P2TokenizedInput;

typedef struct Ii42P2CompiledAtoms
{
    int32 *atom_ids;
    float4 *atom_weights;
    int32 atom_count;
    int32 lexical_atom_count;
    int32 semantic_atom_count;
    double lexical_proxy;
    double semantic_proxy;
    double query_scale;
} Ii42P2CompiledAtoms;

void ii42_p2_tokenize_roberta(
    const char *vocabulary_path,
    const char *merges_path,
    const char *query_text,
    int32 max_length,
    Ii42P2TokenizedInput *output
);

void ii42_p2_tokenizer_cache_clear(void);

void ii42_p2_compile_unified_atoms(
    const char *lexical_vocabulary_path,
    const char *calibration_path,
    const char *query_text,
    const int64 *semantic_ids,
    const float *semantic_weights,
    int32 semantic_count,
    int32 lexical_dims,
    int32 total_dims,
    double global_scale,
    double multiplier,
    double clip_min,
    double clip_max,
    Ii42P2CompiledAtoms *output
);

void ii42_p2_compiler_cache_clear(void);

#endif
