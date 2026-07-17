#ifndef II42_MODEL_DELTA_H
#define II42_MODEL_DELTA_H

#include "postgres.h"

typedef struct Ii42ModelDeltaReader Ii42ModelDeltaReader;

Ii42ModelDeltaReader *ii42_model_delta_reader_open(
    Oid index_oid,
    const char *expected_signature,
    uint32 expected_record_count
);
Size ii42_model_delta_reader_length(const Ii42ModelDeltaReader *reader);
void ii42_model_delta_reader_copy(
    void *reader_context,
    Size offset,
    void *destination,
    Size length
);
void ii42_model_delta_reader_close(Ii42ModelDeltaReader *reader);

#endif
