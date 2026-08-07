from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def read_text(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding='utf-8')


def test_runtime_precision_reloption_defaults_to_fp16() -> None:
    options_c = read_text('src/ii42_am_options.c')

    assert '"runtime_precision"' in options_c
    assert '{"fp16", II42_AM_RUNTIME_PRECISION_FP16}' in options_c
    assert '{"fp32", II42_AM_RUNTIME_PRECISION_FP32}' in options_c
    assert 'II42_AM_RUNTIME_PRECISION_FP16,\n        NULL,' in options_c
    assert '"runtime_precision",\n        "model",' in options_c


def test_runtime_precision_participates_in_index_contract() -> None:
    am_c = read_text('src/ii42_am.c')

    assert 'ii42_am_get_runtime_precision(indexRelation)' in am_c
    assert '"runtime_precision",\n            runtime_precision' in am_c
    assert (
        'config#>>\'{index,runtime_precision}\', '
        in am_c
    )
    assert (
        'ii42_runtime_service_submit_document_prefix_checkout_async(\n'
        '                    builder->model_path,\n'
        '                    builder->checkout_signature,\n'
        '                    builder->runtime_precision,'
        in am_c
    )


def test_document_runtime_pipeline_uses_reorder_buffer() -> None:
    am_c = read_text('src/ii42_am.c')

    assert 'ii42_am_semantic_completion' in am_c
    assert 'next_submit_sequence' in am_c
    assert 'next_apply_sequence' in am_c
    assert 'ii42_am_semantic_builder_find_free_inflight' in am_c
    assert 'ii42_am_semantic_builder_apply_ready_completions' in am_c
    assert 'builder->pending_count == 0' not in am_c
    assert 'inflight_head' not in am_c


def test_semantic_build_abort_cleans_remote_inflight_on_error() -> None:
    am_c = read_text('src/ii42_am.c')

    assert 'PG_CATCH();\n    {\n        ii42_am_semantic_builder_abort' in am_c
    assert (
        'ii42_am_semantic_builder_abort(&build_state);\n'
        '        ii42_index_free(&index);'
        in am_c
    )
    assert (
        'MemoryContextDelete(build_context);\n'
        '        ii42_am_release_unused_malloc();\n'
        '        PG_RE_THROW();'
        in am_c
    )


def test_accelerator_hot_path_avoids_select_fd_limit() -> None:
    semantic_c = read_text('src/ii42_semantic.c')

    assert '#include <poll.h>' in semantic_c
    assert 'FD_SETSIZE' not in semantic_c
    assert 'FD_SET' not in semantic_c
    assert 'select(' not in semantic_c
    assert 'handle->accelerator_checkout_signature' in semantic_c


def test_accelerator_idle_reuse_obeys_connection_close() -> None:
    semantic_c = read_text('src/ii42_semantic.c')
    header = read_text('src/ii42_runtime_service.h')

    assert 'bool accelerator_response_keep_alive;' in header
    assert 'pg_strncasecmp(line, "Connection:", 11)' in semantic_c
    assert 'strstr(connection, "close") != NULL' in semantic_c
    assert 'handle->accelerator_response_keep_alive = keep_alive;' in semantic_c
    assert (
        'if (handle->accelerator_response_keep_alive)\n'
        '                {\n'
        '                    ii42_runtime_accelerator_release_idle_connection'
        in semantic_c
    )


def test_successful_accelerator_request_failures_backoff_softly() -> None:
    semantic_c = read_text('src/ii42_semantic.c')

    assert (
        'if (entry->successes > 0 && entry->consecutive_failures <= 2)\n'
        '    {\n'
        '        backoff = II42_RUNTIME_ACCELERATOR_BACKPRESSURE_MS;'
        in semantic_c
    )


def test_accelerator_weight_is_slot_capacity() -> None:
    semantic_c = read_text('src/ii42_semantic.c')

    assert 'ii42_runtime_accelerator_default_remote_capacity' in semantic_c
    assert 'capacity = Max(target->weight, 1);' in semantic_c
    assert 'pipeline_depth * target_weight' not in semantic_c
    assert 'total_weight' not in semantic_c


def test_prefix_batch_scheduling_is_target_aware() -> None:
    semantic_c = read_text('src/ii42_semantic.c')
    am_c = read_text('src/ii42_am.c')

    assert 'ii42_runtime_accelerator_start_document_prefix_batch' in semantic_c
    assert 'ii42_runtime_accelerator_candidate_batch_size' in semantic_c
    assert 'best_batch_count' in semantic_c
    assert 'ii42_runtime_service_document_response_slots_locked();' in (
        semantic_c
    )
    assert 'ii42_runtime_accelerator_local_score(batch_count) == DBL_MAX' in (
        semantic_c
    )
    assert 'if (submitted_count == 0)' in am_c
    assert (
        'ii42_runtime_service_recommended_document_batch_size();\n'
        '    batch_count = Min('
        not in semantic_c
    )


def test_sql_product_path_passes_index_precision_explicitly() -> None:
    sql = read_text('sql/ii42--0.2.0.sql')

    assert 'runtime_precision text := \'fp16\';' in sql
    assert 'runtime_precision := runtime_config#>>\'{index,runtime_precision}\';' in sql
    assert (
        'onnx_result := ii42_runtime_service_query_atoms(\n'
        '            runtime_config->>\'model_path\',\n'
        '            runtime_precision,\n'
        '            input_text'
        in sql
    )
    assert (
        'onnx_result := ii42_runtime_service_document_atoms_batch(\n'
        '            runtime_config->>\'model_path\',\n'
        '            runtime_precision,\n'
        '            input_texts[chunk_start:chunk_end]'
        in sql
    )
    assert (
        'ii42_runtime_service_atoms_batch_internal(\n'
        '    model_path text,\n'
        '    runtime_precision text,'
        in sql
    )


def test_runtime_queue_session_and_response_are_precision_keyed() -> None:
    semantic_c = read_text('src/ii42_semantic.c')
    header = read_text('src/ii42_runtime_service.h')

    assert 'II42_RUNTIME_SERVICE_VERSION 23' in header
    assert 'char runtime_precision[II42_RUNTIME_SERVICE_PRECISION_MAX_BYTES];' in header
    assert 'entry->runtime_precision, runtime_precision' in semantic_c
    assert (
        'ii42_ort_require_runtime_precision('
        'active_provider, runtime_precision'
        ')' in semantic_c
    )
    assert 'runtime_parameters.provider' not in semantic_c
    assert 'requested_provider = pstrdup("auto");' in semantic_c
    assert 'ii42_ort_auto_provider(' in semantic_c
    assert '"TensorrtExecutionProvider"' in semantic_c
    assert '"trt_fp16_enable"' in semantic_c
    assert '"AllowLowPrecisionAccumulationOnGPU"' in semantic_c
    assert (
        '\\"fp16_fallback_order\\":[\\"tensorrt\\",\\"coreml\\",'
        '\\"cuda\\",\\"cpu\\"]'
        in semantic_c
    )
    assert (
        '\\"fp32_fallback_order\\":[\\"cuda\\",\\"tensorrt\\",'
        '\\"coreml\\",\\"cpu\\"]'
        in semantic_c
    )
    assert 'ii42 fp16 inference requires a fp16-capable provider' not in (
        semantic_c
    )
    assert 'appendStringInfoString(&json, "},\\"runtime_precision\\":");' in semantic_c


def test_runtime_server_requires_matching_precision() -> None:
    server_cc = read_text('src/ii42_runtime_server.cc')

    assert 'std::string runtime_precision = "fp16";' in server_cc
    assert 'model_.runtime_precision' in server_cc
    assert 'expected_runtime_precision' in server_cc
    assert '"runtime_precision"' in server_cc
    assert 'runtime precision mismatch' in server_cc
