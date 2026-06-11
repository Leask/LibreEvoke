#ifndef II42_RUNTIME_SERVICE_H
#define II42_RUNTIME_SERVICE_H

#include "postgres.h"

#include "storage/spin.h"
#include "utils/timestamp.h"

#define II42_RUNTIME_SERVICE_MAGIC UINT32_C(0x52543249)
#define II42_RUNTIME_SERVICE_VERSION 2
#define II42_RUNTIME_SERVICE_TEXT_MAX_BYTES (64 * 1024)
#define II42_RUNTIME_SERVICE_RESULT_MAX_BYTES (4 * 1024 * 1024)
#define II42_RUNTIME_SERVICE_ERROR_MAX_BYTES 2048
#define II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES 32
#define II42_RUNTIME_SERVICE_QUEUE_TIMEOUT_MS 30000.0
#define II42_RUNTIME_SERVICE_RESPONSE_TIMEOUT_MS 30000.0

typedef struct ii42_runtime_service_control
{
    uint32 magic;
    uint32 version;
    slock_t mutex;
    bool worker_started;
    bool worker_ready;
    bool request_pending;
    bool request_processing;
    bool response_ready;
    bool response_error;
    pid_t worker_pid;
    uint64 request_id;
    uint64 completed_request_id;
    uint64 requests;
    uint64 successes;
    uint64 failures;
    uint64 busy_rejections;
    uint64 queue_waits;
    uint64 queue_timeouts;
    uint64 queue_total_wait_ms;
    uint64 queue_max_wait_ms;
    TimestampTz worker_started_at;
    TimestampTz last_request_at;
    TimestampTz last_response_at;
    char provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    char active_provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    char model_path[MAXPGPATH];
    Size query_len;
    Size result_len;
    char query_text[II42_RUNTIME_SERVICE_TEXT_MAX_BYTES];
    char result_json[II42_RUNTIME_SERVICE_RESULT_MAX_BYTES];
    char error[II42_RUNTIME_SERVICE_ERROR_MAX_BYTES];
} ii42_runtime_service_control;

extern ii42_runtime_service_control *ii42_runtime_service;

extern PGDLLEXPORT void ii42_runtime_worker_main(Datum main_arg);

#endif
