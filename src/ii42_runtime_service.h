#ifndef II42_RUNTIME_SERVICE_H
#define II42_RUNTIME_SERVICE_H

#include "postgres.h"

#include "storage/lwlock.h"
#include "utils/timestamp.h"

#define II42_LWLOCK_TRANCHE_NAME "ii42"
#define II42_LWLOCK_TRANCHE_COUNT 2
#define II42_RUNTIME_SERVICE_LOCK_INDEX 0
#define II42_SHARED_PRELOAD_LOCK_INDEX 1
#define II42_RUNTIME_SERVICE_MAGIC UINT32_C(0x52543249)
#define II42_RUNTIME_SERVICE_VERSION 8
#define II42_RUNTIME_SERVICE_TEXT_MAX_BYTES (64 * 1024)
#define II42_RUNTIME_SERVICE_RESULT_MAX_BYTES (4 * 1024 * 1024)
#define II42_RUNTIME_SERVICE_ERROR_MAX_BYTES 2048
#define II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES 32
#define II42_RUNTIME_SERVICE_QUEUE_CAPACITY 64
#define II42_RUNTIME_SERVICE_RESPONSE_CAPACITY 8
#define II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT UINT32_MAX
#define II42_RUNTIME_SERVICE_MAX_BATCH_SIZE 32
#define II42_RUNTIME_SERVICE_MAX_PENDING_DOCUMENT_REQUESTS 2
#define II42_RUNTIME_SERVICE_RESTART_SECONDS 5

typedef enum ii42_runtime_request_kind
{
    II42_RUNTIME_REQUEST_QUERY = 1,
    II42_RUNTIME_REQUEST_DOCUMENT = 2
} ii42_runtime_request_kind;

typedef struct ii42_runtime_service_request
{
    bool occupied;
    bool canceled;
    uint64 request_id;
    pid_t caller_pid;
    uint32 response_slot;
    double enqueued_ms;
    uint32 request_kind;
    bool batch_response;
    uint32 batch_count;
    Size query_len;
    char model_path[MAXPGPATH];
    uint32 text_offsets[II42_RUNTIME_SERVICE_MAX_BATCH_SIZE + 1];
    char query_text[II42_RUNTIME_SERVICE_TEXT_MAX_BYTES];
} ii42_runtime_service_request;

typedef struct ii42_runtime_service_response
{
    bool occupied;
    bool ready;
    bool writing;
    bool error;
    uint64 request_id;
    pid_t owner_pid;
    Size result_len;
    char result_json[II42_RUNTIME_SERVICE_RESULT_MAX_BYTES];
    char error_message[II42_RUNTIME_SERVICE_ERROR_MAX_BYTES];
} ii42_runtime_service_response;

typedef struct ii42_runtime_service_control
{
    uint32 magic;
    uint32 version;
    bool worker_started;
    bool worker_ready;
    bool request_pending;
    bool request_processing;
    pid_t worker_pid;
    pid_t processing_owner_pid;
    uint32 processing_response_slot;
    uint32 processing_batch_count;
    uint64 request_id;
    uint64 processing_request_id;
    uint64 last_completed_request_id;
    uint64 requests;
    uint64 successes;
    uint64 failures;
    uint64 busy_rejections;
    uint64 canceled_requests;
    uint64 orphan_responses;
    uint64 worker_recoveries;
    uint64 queue_waits;
    uint64 queue_total_wait_ms;
    uint64 queue_max_wait_ms;
    uint64 runtime_runs;
    uint64 runtime_total_us;
    uint64 runtime_max_us;
    uint64 encoded_texts;
    uint64 batch_successes;
    uint32 last_batch_size;
    uint32 max_observed_batch_size;
    uint32 queue_head;
    uint32 queue_tail;
    uint32 queue_count;
    uint32 queue_max_depth;
    TimestampTz worker_started_at;
    TimestampTz last_request_at;
    TimestampTz last_response_at;
    char provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    char active_provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    ii42_runtime_service_request queue[II42_RUNTIME_SERVICE_QUEUE_CAPACITY];
    ii42_runtime_service_response
        responses[II42_RUNTIME_SERVICE_RESPONSE_CAPACITY];
} ii42_runtime_service_control;

extern ii42_runtime_service_control *ii42_runtime_service;
extern LWLock *ii42_runtime_service_lock;

extern PGDLLEXPORT void ii42_runtime_worker_main(Datum main_arg);

#endif
