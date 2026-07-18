#ifndef II42_SEMANTIC_H
#define II42_SEMANTIC_H

#include "postgres.h"

bytea *ii42_semantic_build_compact_payload(
    uint32 impact_head_size,
    uint32 doc_count,
    uint32 atom_count,
    const uint32 *doc_starts,
    const uint32 *doc_atom_ids,
    const float4 *doc_impacts,
    uint32 doc_pair_count,
    const uint32 *head_starts,
    const uint32 *head_doc_ords,
    const float4 *head_impacts,
    uint32 head_pair_count
);

typedef struct Ii42SemanticReader Ii42SemanticReader;

Ii42SemanticReader *ii42_semantic_reader_open_expected(
    Oid index_oid,
    const char *expected_signature,
    uint32 expected_record_count
);
Ii42SemanticReader *ii42_semantic_reader_open(Oid index_oid);
Size ii42_semantic_reader_length(const Ii42SemanticReader *reader);
uint32 ii42_semantic_reader_doc_count(
    const Ii42SemanticReader *reader
);
void ii42_semantic_reader_copy_tids(
    Ii42SemanticReader *reader,
    ItemPointerData *destination,
    uint32 destination_count
);
void ii42_semantic_reader_copy(
    void *reader_context,
    Size offset,
    void *destination,
    Size length
);
void ii42_semantic_reader_close(Ii42SemanticReader *reader);

#endif
