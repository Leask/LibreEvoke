#include <arpa/inet.h>
#include <errno.h>
#include <jansson.h>
#include <libpq-fe.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int DEFAULT_PORT = 8042;
constexpr int DEFAULT_MAX_BATCH_SIZE = 32;
constexpr int DEFAULT_WORKER_COUNT = 1;
constexpr size_t DEFAULT_MAX_REQUEST_BYTES = 1U << 20;
constexpr const char *JSON_CONTENT_TYPE = "application/json";

volatile sig_atomic_t stop_requested = 0;
int listen_fd = -1;

struct Options {
    std::string dsn = "dbname=postgres";
    std::string model_path;
    std::string runtime_precision = "fp16";
    std::string host = "127.0.0.1";
    int port = DEFAULT_PORT;
    int max_batch_size = DEFAULT_MAX_BATCH_SIZE;
    int max_delay_ms = 5;
    int request_timeout_s = 300;
    int worker_count = DEFAULT_WORKER_COUNT;
    size_t max_request_bytes = DEFAULT_MAX_REQUEST_BYTES;
};

struct HttpError : public std::runtime_error {
    int status;
    std::string detail;

    HttpError(int status_code, const std::string &message)
        : std::runtime_error(message), status(status_code)
    {
    }

    HttpError(
        int status_code,
        const std::string &message,
        const std::string &detail_message
    )
        : std::runtime_error(message),
          status(status_code),
          detail(detail_message)
    {
    }
};

class JsonPtr {
public:
    JsonPtr() = default;

    explicit JsonPtr(json_t *value) : value_(value)
    {
    }

    ~JsonPtr()
    {
        json_decref(value_);
    }

    JsonPtr(const JsonPtr &) = delete;
    JsonPtr &operator=(const JsonPtr &) = delete;

    JsonPtr(JsonPtr &&other) noexcept : value_(other.value_)
    {
        other.value_ = nullptr;
    }

    JsonPtr &operator=(JsonPtr &&other) noexcept
    {
        if (this != &other) {
            json_decref(value_);
            value_ = other.value_;
            other.value_ = nullptr;
        }
        return *this;
    }

    json_t *get() const
    {
        return value_;
    }

    json_t *release()
    {
        json_t *value = value_;
        value_ = nullptr;
        return value;
    }

private:
    json_t *value_ = nullptr;
};

std::string dump_json(json_t *root)
{
    char *raw = json_dumps(root, JSON_COMPACT);
    if (raw == nullptr) {
        throw std::runtime_error("could not serialize JSON response");
    }
    std::string result(raw);
    free(raw);
    return result;
}

JsonPtr parse_json_body(const std::string &body)
{
    json_error_t error;
    json_t *root = json_loadb(body.data(), body.size(), 0, &error);
    if (root == nullptr) {
        throw HttpError(400, "invalid JSON body", error.text);
    }
    if (!json_is_object(root)) {
        json_decref(root);
        throw HttpError(400, "JSON body must be an object");
    }
    return JsonPtr(root);
}

void json_set_string(json_t *object, const char *key, const std::string &value)
{
    json_t *string_value = json_string(value.c_str());
    if (string_value == nullptr) {
        throw std::runtime_error("could not construct JSON string");
    }
    json_object_set_new(object, key, string_value);
}

std::string json_error_body(
    const std::string &message,
    const std::string &detail = ""
)
{
    JsonPtr root(json_object());
    json_set_string(root.get(), "error", message);
    if (!detail.empty()) {
        json_set_string(root.get(), "detail", detail);
    }
    return dump_json(root.get());
}

void check_json_alloc(json_t *value)
{
    if (value == nullptr) {
        throw std::runtime_error("could not allocate JSON value");
    }
}

class PgResult {
public:
    PgResult(PGconn *connection, PGresult *result)
        : connection_(connection), result_(result)
    {
        if (result_ == nullptr) {
            throw std::runtime_error(PQerrorMessage(connection_));
        }
    }

    ~PgResult()
    {
        PQclear(result_);
    }

    PgResult(const PgResult &) = delete;
    PgResult &operator=(const PgResult &) = delete;

    ExecStatusType status() const
    {
        return PQresultStatus(result_);
    }

    int rows() const
    {
        return PQntuples(result_);
    }

    const char *value(int row, int column) const
    {
        if (PQgetisnull(result_, row, column)) {
            return "";
        }
        return PQgetvalue(result_, row, column);
    }

    void require_tuples() const
    {
        if (status() != PGRES_TUPLES_OK) {
            std::string error = PQresultErrorMessage(result_);
            if (error.empty()) {
                error = PQerrorMessage(connection_);
            }
            throw std::runtime_error(error);
        }
    }

private:
    PGconn *connection_;
    PGresult *result_;
};

class PgClient {
public:
    explicit PgClient(std::string dsn) : dsn_(std::move(dsn))
    {
        connect();
    }

    ~PgClient()
    {
        if (connection_ != nullptr) {
            PQfinish(connection_);
        }
    }

    PgClient(const PgClient &) = delete;
    PgClient &operator=(const PgClient &) = delete;

    std::string scalar(
        const std::string &sql,
        const std::vector<std::string> &params
    )
    {
        PgResult result(connection_, exec_params(sql, params));
        result.require_tuples();
        if (result.rows() != 1) {
            throw std::runtime_error("database query returned no row");
        }
        return result.value(0, 0);
    }

    std::vector<std::string> row(
        const std::string &sql,
        const std::vector<std::string> &params,
        int expected_columns
    )
    {
        PgResult result(connection_, exec_params(sql, params));
        std::vector<std::string> values;

        result.require_tuples();
        if (result.rows() != 1) {
            throw std::runtime_error("database query returned no row");
        }
        values.reserve(static_cast<size_t>(expected_columns));
        for (int column = 0; column < expected_columns; column++) {
            values.emplace_back(result.value(0, column));
        }
        return values;
    }

    PGresult *exec_params(
        const std::string &sql,
        const std::vector<std::string> &params
    )
    {
        std::vector<const char *> values;

        values.reserve(params.size());
        for (const std::string &param : params) {
            values.push_back(param.c_str());
        }
        return PQexecParams(
            connection_,
            sql.c_str(),
            static_cast<int>(params.size()),
            nullptr,
            values.empty() ? nullptr : values.data(),
            nullptr,
            nullptr,
            0
        );
    }

private:
    void connect()
    {
        connection_ = PQconnectdb(dsn_.c_str());
        if (connection_ == nullptr || PQstatus(connection_) != CONNECTION_OK) {
            std::string error = connection_ == nullptr
                ? "could not allocate PostgreSQL connection"
                : PQerrorMessage(connection_);
            if (connection_ != nullptr) {
                PQfinish(connection_);
                connection_ = nullptr;
            }
            throw std::runtime_error(error);
        }
    }

    std::string dsn_;
    PGconn *connection_ = nullptr;
};

struct ModelInfo {
    std::string model_path;
    std::string model_id;
    std::string checkout_signature;
    std::string runtime_precision;
    std::string runtime_abi;
    std::string runtime_output_json = "{}";
    JsonPtr runtime_output;
    std::string provider;
    std::string active_provider;
    int max_batch_size = DEFAULT_MAX_BATCH_SIZE;
};

std::string normalize_runtime_precision(const std::string &value)
{
    std::string normalized = value.empty() ? "fp16" : value;

    std::transform(
        normalized.begin(),
        normalized.end(),
        normalized.begin(),
        [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        }
    );
    if (normalized != "fp16" && normalized != "fp32") {
        throw std::runtime_error(
            "runtime precision must be one of fp16 or fp32"
        );
    }
    return normalized;
}

ModelInfo load_model(const Options &options)
{
    PgClient client(options.dsn);
    ModelInfo model;
    std::string path = options.model_path;

    if (path.empty()) {
        path = client.scalar(
            "SELECT ii42_packaged_model_path_internal()::text",
            {}
        );
    }

    std::string sql =
        "WITH p AS ("
        "    SELECT ii42_index_runtime_plan_internal($1::text) AS plan"
        ") "
        "SELECT "
        "    plan->>'model_path',"
        "    plan->>'model_id',"
        "    plan->>'checkout_signature',"
        "    plan->>'runtime_abi',"
        "    COALESCE(plan->'runtime_output', '{}'::jsonb)::text,"
        "    COALESCE(plan#>>'{runtime_service,provider}', ''),"
        "    COALESCE(plan#>>'{runtime_service,active_provider}', ''),"
        "    COALESCE("
        "        (plan#>>'{runtime_parameters,max_batch_size}')::int,"
        "        32"
        "    )::text "
        "FROM p";
    std::vector<std::string> row = client.row(sql, {path}, 8);

    model.model_path = row[0];
    model.model_id = row[1];
    model.checkout_signature = row[2];
    model.runtime_precision = normalize_runtime_precision(
        options.runtime_precision
    );
    model.runtime_abi = row[3];
    model.runtime_output_json = row[4];
    model.provider = row[5];
    model.active_provider = row[6];
    model.max_batch_size = std::clamp(
        std::atoi(row[7].c_str()),
        1,
        DEFAULT_MAX_BATCH_SIZE
    );

    json_error_t error;
    json_t *runtime_output = json_loads(
        model.runtime_output_json.c_str(),
        0,
        &error
    );
    if (runtime_output == nullptr || !json_is_object(runtime_output)) {
        json_decref(runtime_output);
        throw std::runtime_error("runtime plan returned invalid output JSON");
    }
    model.runtime_output = JsonPtr(runtime_output);
    return model;
}

class RuntimePgClient {
public:
    RuntimePgClient(
        std::string dsn,
        std::string model_path,
        std::string runtime_precision
    )
        : client_(std::move(dsn)),
          model_path_(std::move(model_path)),
          runtime_precision_(std::move(runtime_precision))
    {
    }

    std::string encode(
        const std::string &mode,
        const std::vector<std::string> &texts
    )
    {
        std::ostringstream sql;
        std::vector<std::string> params;

        params.reserve(texts.size() + 3);
        params.push_back(model_path_);
        params.push_back(runtime_precision_);
        params.push_back(mode);
        sql << "SELECT ii42_runtime_service_atoms_batch_internal("
            << "$1::text, $2::text, $3::text, ARRAY[";
        for (size_t i = 0; i < texts.size(); i++) {
            if (i > 0) {
                sql << ',';
            }
            sql << '$' << (i + 4) << "::text";
            params.push_back(texts[i]);
        }
        sql << "]::text[])::text";
        return client_.scalar(sql.str(), params);
    }

private:
    PgClient client_;
    std::string model_path_;
    std::string runtime_precision_;
};

struct WorkItem {
    std::string mode;
    std::vector<std::string> texts;
    std::string expected_checkout_signature;
    std::string expected_runtime_precision;
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    std::atomic_bool canceled{false};
    int status = 200;
    std::string body;
};

class RuntimeBatcher {
public:
    RuntimeBatcher(
        Options options,
        ModelInfo model
    )
        : options_(std::move(options)), model_(std::move(model))
    {
        max_batch_size_ = std::clamp(
            options_.max_batch_size,
            1,
            model_.max_batch_size
        );
        int worker_count = std::clamp(options_.worker_count, 1, 64);

        for (int i = 0; i < worker_count; i++) {
            workers_.emplace_back(&RuntimeBatcher::worker_main, this);
        }
    }

    ~RuntimeBatcher()
    {
        {
            std::lock_guard<std::mutex> guard(queue_mutex_);
            stop_ = true;
        }
        queue_cv_.notify_all();
        for (std::thread &worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    RuntimeBatcher(const RuntimeBatcher &) = delete;
    RuntimeBatcher &operator=(const RuntimeBatcher &) = delete;

    const ModelInfo &model() const
    {
        return model_;
    }

    int queue_depth() const
    {
        std::lock_guard<std::mutex> guard(queue_mutex_);
        return static_cast<int>(queue_.size());
    }

    int max_batch_size() const
    {
        return max_batch_size_;
    }

    std::pair<int, std::string> submit(
        const std::string &mode,
        std::vector<std::string> texts,
        const std::string &expected_checkout_signature,
        const std::string &expected_runtime_precision
    )
    {
        validate(
            mode,
            texts,
            expected_checkout_signature,
            expected_runtime_precision
        );

        auto item = std::make_shared<WorkItem>();
        item->mode = mode;
        item->texts = std::move(texts);
        item->expected_checkout_signature = expected_checkout_signature;
        item->expected_runtime_precision = normalize_runtime_precision(
            expected_runtime_precision
        );

        {
            std::lock_guard<std::mutex> guard(queue_mutex_);
            queue_.push_back(item);
        }
        queue_cv_.notify_one();

        std::unique_lock<std::mutex> lock(item->mutex);
        bool completed = item->cv.wait_for(
            lock,
            std::chrono::seconds(options_.request_timeout_s),
            [&item] { return item->done; }
        );
        if (!completed) {
            item->canceled.store(true);
            throw HttpError(504, "runtime request timed out");
        }
        return {item->status, item->body};
    }

private:
    void validate(
        const std::string &mode,
        const std::vector<std::string> &texts,
        const std::string &expected_checkout_signature,
        const std::string &expected_runtime_precision
    ) const
    {
        if (mode != "document" && mode != "query") {
            throw HttpError(400, "unsupported encode mode", mode);
        }
        if (expected_checkout_signature != model_.checkout_signature) {
            throw HttpError(
                409,
                "model checkout mismatch",
                "expected " + expected_checkout_signature +
                    ", service has " + model_.checkout_signature
            );
        }
        std::string normalized_precision;
        try {
            normalized_precision =
                normalize_runtime_precision(expected_runtime_precision);
        } catch (const std::exception &error) {
            throw HttpError(400, "invalid runtime precision", error.what());
        }
        if (normalized_precision != model_.runtime_precision) {
            throw HttpError(
                409,
                "runtime precision mismatch",
                "expected " + expected_runtime_precision +
                    ", service has " + model_.runtime_precision
            );
        }
        if (texts.empty() ||
            texts.size() > static_cast<size_t>(max_batch_size_)) {
            throw HttpError(
                400,
                "invalid text batch size",
                "count must be between 1 and " +
                    std::to_string(max_batch_size_)
            );
        }
        for (size_t i = 0; i < texts.size(); i++) {
            if (texts[i].empty()) {
                throw HttpError(
                    400,
                    "text entries must be non-empty strings",
                    "offset=" + std::to_string(i)
                );
            }
        }
    }

    std::shared_ptr<WorkItem> pop_first()
    {
        std::unique_lock<std::mutex> lock(queue_mutex_);

        queue_cv_.wait(lock, [this] {
            return stop_ || !queue_.empty();
        });
        if (stop_ && queue_.empty()) {
            return nullptr;
        }
        auto item = queue_.front();
        queue_.pop_front();
        return item;
    }

    void worker_main()
    {
        RuntimePgClient client(
            options_.dsn,
            model_.model_path,
            model_.runtime_precision
        );

        while (!stop_requested) {
            auto first = pop_first();
            if (first == nullptr) {
                return;
            }
            if (first->canceled.load()) {
                continue;
            }
            std::vector<std::shared_ptr<WorkItem>> items{first};
            size_t total = first->texts.size();
            auto deadline = std::chrono::steady_clock::now() +
                std::chrono::milliseconds(options_.max_delay_ms);

            while (total < static_cast<size_t>(max_batch_size_)) {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                if (queue_.empty()) {
                    if (queue_cv_.wait_until(lock, deadline) ==
                        std::cv_status::timeout) {
                        break;
                    }
                }
                if (queue_.empty()) {
                    continue;
                }
                auto candidate = queue_.front();
                if (candidate->canceled.load()) {
                    queue_.pop_front();
                    continue;
                }
                bool compatible =
                    candidate->mode == first->mode &&
                    candidate->expected_checkout_signature ==
                        first->expected_checkout_signature &&
                    candidate->expected_runtime_precision ==
                        first->expected_runtime_precision &&
                    total + candidate->texts.size() <=
                        static_cast<size_t>(max_batch_size_);
                if (!compatible) {
                    break;
                }
                queue_.pop_front();
                total += candidate->texts.size();
                items.push_back(candidate);
            }
            execute_batch(client, items);
        }
    }

    void execute_batch(
        RuntimePgClient &client,
        const std::vector<std::shared_ptr<WorkItem>> &items
    )
    {
        std::vector<std::string> texts;
        std::vector<std::pair<size_t, size_t>> ranges;

        for (const auto &item : items) {
            size_t start = texts.size();
            texts.insert(texts.end(), item->texts.begin(), item->texts.end());
            ranges.push_back({start, texts.size()});
        }

        try {
            std::string envelope_json = client.encode(items[0]->mode, texts);
            JsonPtr envelope(parse_json(envelope_json));
            json_t *checkout = json_object_get(
                envelope.get(),
                "checkout_signature"
            );
            const char *checkout_value = json_string_value(checkout);
            if (checkout_value == nullptr ||
                model_.checkout_signature != checkout_value) {
                throw HttpError(
                    502,
                    "runtime returned the wrong checkout",
                    model_.checkout_signature
                );
            }
            json_t *precision = json_object_get(
                envelope.get(),
                "runtime_precision"
            );
            const char *precision_value = json_string_value(precision);
            if (precision_value == nullptr ||
                model_.runtime_precision != precision_value) {
                throw HttpError(
                    502,
                    "runtime returned the wrong precision",
                    model_.runtime_precision
                );
            }

            json_t *results = json_object_get(envelope.get(), "results");
            if (!json_is_array(results) ||
                json_array_size(results) != texts.size()) {
                throw HttpError(502, "runtime returned an invalid result count");
            }
            for (size_t i = 0; i < items.size(); i++) {
                set_item_result(
                    items[i],
                    200,
                    response_envelope(
                        items[0]->mode,
                        results,
                        ranges[i].first,
                        ranges[i].second
                    )
                );
            }
        } catch (const HttpError &error) {
            for (const auto &item : items) {
                set_item_result(
                    item,
                    error.status,
                    json_error_body(error.what(), error.detail)
                );
            }
        } catch (const std::exception &error) {
            for (const auto &item : items) {
                set_item_result(
                    item,
                    500,
                    json_error_body("runtime request failed", error.what())
                );
            }
        }
    }

    json_t *parse_json(const std::string &body) const
    {
        json_error_t error;
        json_t *root = json_loadb(body.data(), body.size(), 0, &error);
        if (root == nullptr || !json_is_object(root)) {
            json_decref(root);
            throw HttpError(502, "runtime returned invalid JSON", error.text);
        }
        return root;
    }

    std::string response_envelope(
        const std::string &mode,
        json_t *batch_results,
        size_t start,
        size_t end
    ) const
    {
        JsonPtr root(json_object());
        check_json_alloc(root.get());
        json_set_string(root.get(), "model_id", model_.model_id);
        json_set_string(root.get(), "model_path", model_.model_path);
        json_set_string(
            root.get(),
            "checkout_signature",
            model_.checkout_signature
        );
        json_set_string(root.get(), "runtime_abi", model_.runtime_abi);
        json_set_string(
            root.get(),
            "runtime_precision",
            model_.runtime_precision
        );
        json_object_set_new(
            root.get(),
            "runtime_output",
            json_deep_copy(model_.runtime_output.get())
        );
        json_set_string(root.get(), "provider", model_.provider);
        json_set_string(root.get(), "active_provider", model_.active_provider);
        json_set_string(root.get(), "mode", mode);

        json_t *results = json_array();
        check_json_alloc(results);
        for (size_t i = start; i < end; i++) {
            json_array_append(results, json_array_get(batch_results, i));
        }
        json_object_set_new(root.get(), "results", results);
        return dump_json(root.get());
    }

    void set_item_result(
        const std::shared_ptr<WorkItem> &item,
        int status,
        const std::string &body
    )
    {
        {
            std::lock_guard<std::mutex> guard(item->mutex);
            item->status = status;
            item->body = body;
            item->done = true;
        }
        item->cv.notify_one();
    }

    Options options_;
    ModelInfo model_;
    int max_batch_size_ = DEFAULT_MAX_BATCH_SIZE;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<WorkItem>> queue_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

void send_all(int fd, const std::string &data)
{
    const char *ptr = data.data();
    size_t remaining = data.size();

    while (remaining > 0) {
        ssize_t written = send(fd, ptr, remaining, 0);
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            return;
        }
        if (written == 0) {
            return;
        }
        ptr += written;
        remaining -= static_cast<size_t>(written);
    }
}

void write_response(
    int fd,
    int status,
    const std::string &body,
    const std::string &content_type = JSON_CONTENT_TYPE
)
{
    std::ostringstream response;
    const char *reason = "OK";

    if (status == 400) {
        reason = "Bad Request";
    } else if (status == 404) {
        reason = "Not Found";
    } else if (status == 409) {
        reason = "Conflict";
    } else if (status == 500) {
        reason = "Internal Server Error";
    } else if (status == 502) {
        reason = "Bad Gateway";
    } else if (status == 504) {
        reason = "Gateway Timeout";
    }
    response << "HTTP/1.1 " << status << ' ' << reason << "\r\n"
             << "Content-Type: " << content_type << "\r\n"
             << "Content-Length: " << body.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << body;
    send_all(fd, response.str());
}

void write_error(
    int fd,
    int status,
    const std::string &message,
    const std::string &detail = ""
)
{
    write_response(fd, status, json_error_body(message, detail));
}

std::string lower_header_name(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return value;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

HttpRequest read_request(int fd, size_t max_request_bytes)
{
    std::string raw;
    char buffer[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t got = recv(fd, buffer, sizeof(buffer), 0);
        if (got <= 0) {
            throw HttpError(400, "empty request");
        }
        raw.append(buffer, static_cast<size_t>(got));
        if (raw.size() > 64 * 1024) {
            throw HttpError(400, "request header is too large");
        }
        header_end = raw.find("\r\n\r\n");
    }

    std::string header = raw.substr(0, header_end);
    std::istringstream header_stream(header);
    std::string request_line;
    HttpRequest request;
    size_t content_length = 0;

    std::getline(header_stream, request_line);
    if (!request_line.empty() && request_line.back() == '\r') {
        request_line.pop_back();
    }
    {
        std::istringstream line_stream(request_line);
        std::string version;
        line_stream >> request.method >> request.path >> version;
        if (request.method.empty() || request.path.empty()) {
            throw HttpError(400, "invalid request line");
        }
    }

    std::string line;
    while (std::getline(header_stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        size_t separator = line.find(':');
        if (separator == std::string::npos) {
            continue;
        }
        std::string name = lower_header_name(line.substr(0, separator));
        std::string value = line.substr(separator + 1);
        while (!value.empty() && value.front() == ' ') {
            value.erase(value.begin());
        }
        if (name == "content-length") {
            try {
                content_length = static_cast<size_t>(std::stoul(value));
            } catch (const std::exception &) {
                throw HttpError(400, "invalid content length");
            }
        }
    }
    if (content_length > max_request_bytes) {
        throw HttpError(400, "invalid request body size");
    }

    size_t body_start = header_end + 4;
    while (raw.size() < body_start + content_length) {
        ssize_t got = recv(fd, buffer, sizeof(buffer), 0);
        if (got <= 0) {
            throw HttpError(400, "incomplete request body");
        }
        raw.append(buffer, static_cast<size_t>(got));
    }
    request.body = raw.substr(body_start, content_length);
    return request;
}

std::vector<std::string> read_texts(json_t *payload)
{
    json_t *texts_json = json_object_get(payload, "texts");
    std::vector<std::string> texts;

    if (!json_is_array(texts_json)) {
        throw HttpError(400, "texts must be an array");
    }
    size_t index;
    json_t *value;
    json_array_foreach(texts_json, index, value) {
        const char *text = json_string_value(value);
        if (text == nullptr) {
            throw HttpError(
                400,
                "text entries must be non-empty strings",
                "offset=" + std::to_string(index)
            );
        }
        texts.emplace_back(text);
    }
    return texts;
}

std::string read_string_default(
    json_t *payload,
    const char *key,
    const std::string &default_value
)
{
    json_t *value = json_object_get(payload, key);

    if (value == nullptr) {
        return default_value;
    }
    if (!json_is_string(value)) {
        throw HttpError(400, std::string(key) + " must be a string");
    }
    return json_string_value(value);
}

std::string health_body(const RuntimeBatcher &batcher)
{
    JsonPtr root(json_object());
    check_json_alloc(root.get());
    json_object_set_new(root.get(), "ok", json_true());
    json_set_string(root.get(), "model_id", batcher.model().model_id);
    json_set_string(
        root.get(),
        "checkout_signature",
        batcher.model().checkout_signature
    );
    json_set_string(
        root.get(),
        "runtime_precision",
        batcher.model().runtime_precision
    );
    json_object_set_new(root.get(), "queue_depth", json_integer(
        batcher.queue_depth()
    ));
    return dump_json(root.get());
}

std::string model_body(const RuntimeBatcher &batcher)
{
    const ModelInfo &model = batcher.model();
    JsonPtr root(json_object());

    check_json_alloc(root.get());
    json_set_string(root.get(), "model_id", model.model_id);
    json_set_string(root.get(), "model_path", model.model_path);
    json_set_string(root.get(), "checkout_signature", model.checkout_signature);
    json_set_string(root.get(), "runtime_precision", model.runtime_precision);
    json_set_string(root.get(), "runtime_abi", model.runtime_abi);
    json_object_set_new(
        root.get(),
        "runtime_output",
        json_deep_copy(model.runtime_output.get())
    );
    json_set_string(root.get(), "provider", model.provider);
    json_set_string(root.get(), "active_provider", model.active_provider);
    json_object_set_new(
        root.get(),
        "max_batch_size",
        json_integer(batcher.max_batch_size())
    );
    return dump_json(root.get());
}

void handle_connection(
    int fd,
    std::shared_ptr<RuntimeBatcher> batcher,
    size_t max_request_bytes
)
{
    try {
        HttpRequest request = read_request(fd, max_request_bytes);

        if (request.method == "GET" && request.path == "/health") {
            write_response(fd, 200, health_body(*batcher));
        } else if (request.method == "GET" && request.path == "/v1/models") {
            write_response(fd, 200, model_body(*batcher));
        } else if (request.method == "POST" && request.path == "/v1/encode") {
            JsonPtr payload = parse_json_body(request.body);
            std::string mode = read_string_default(
                payload.get(),
                "mode",
                "document"
            );
            std::string checkout = read_string_default(
                payload.get(),
                "checkout_signature",
                ""
            );
            std::string runtime_precision = read_string_default(
                payload.get(),
                "runtime_precision",
                ""
            );
            auto result = batcher->submit(
                mode,
                read_texts(payload.get()),
                checkout,
                runtime_precision
            );
            write_response(fd, result.first, result.second);
        } else {
            write_error(fd, 404, "not found");
        }
    } catch (const HttpError &error) {
        write_error(fd, error.status, error.what(), error.detail);
    } catch (const std::exception &error) {
        write_error(fd, 500, "internal server error", error.what());
    }
    close(fd);
}

void handle_signal(int)
{
    stop_requested = 1;
    if (listen_fd >= 0) {
        close(listen_fd);
        listen_fd = -1;
    }
}

int bind_listener(const std::string &host, int port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    int enabled = 1;
    sockaddr_in address;

    if (fd < 0) {
        throw std::runtime_error("could not create socket");
    }
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));
    std::memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        close(fd);
        throw std::runtime_error("host must be an IPv4 address");
    }
    if (bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0) {
        std::string error = std::strerror(errno);
        close(fd);
        throw std::runtime_error("could not bind listener: " + error);
    }
    if (listen(fd, 128) < 0) {
        std::string error = std::strerror(errno);
        close(fd);
        throw std::runtime_error("could not listen: " + error);
    }
    return fd;
}

void print_help(const char *program)
{
    std::cerr
        << "Usage: " << program << " [options]\n"
        << "  --dsn DSN\n"
        << "  --model-path PATH\n"
        << "  --runtime-precision fp16|fp32\n"
        << "  --host IPV4\n"
        << "  --port PORT\n"
        << "  --max-batch-size N\n"
        << "  --max-delay-ms N\n"
        << "  --request-timeout-s N\n"
        << "  --worker-count N\n"
        << "  --max-request-bytes N\n";
}

int parse_positive_int(const std::string &value, const char *name)
{
    int parsed = std::stoi(value);

    if (parsed <= 0) {
        throw std::runtime_error(std::string(name) + " must be positive");
    }
    return parsed;
}

Options parse_args(int argc, char **argv)
{
    Options options;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto require_value = [&](const char *name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string(name) + " requires value");
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_help(argv[0]);
            std::exit(0);
        } else if (arg == "--dsn") {
            options.dsn = require_value("--dsn");
        } else if (arg == "--model-path") {
            options.model_path = require_value("--model-path");
        } else if (arg == "--runtime-precision") {
            options.runtime_precision = normalize_runtime_precision(
                require_value("--runtime-precision")
            );
        } else if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_positive_int(require_value("--port"), "--port");
        } else if (arg == "--max-batch-size") {
            options.max_batch_size = parse_positive_int(
                require_value("--max-batch-size"),
                "--max-batch-size"
            );
        } else if (arg == "--max-delay-ms") {
            options.max_delay_ms = parse_positive_int(
                require_value("--max-delay-ms"),
                "--max-delay-ms"
            );
        } else if (arg == "--request-timeout-s") {
            options.request_timeout_s = parse_positive_int(
                require_value("--request-timeout-s"),
                "--request-timeout-s"
            );
        } else if (arg == "--worker-count") {
            options.worker_count = parse_positive_int(
                require_value("--worker-count"),
                "--worker-count"
            );
        } else if (arg == "--max-request-bytes") {
            options.max_request_bytes = static_cast<size_t>(
                parse_positive_int(
                    require_value("--max-request-bytes"),
                    "--max-request-bytes"
                )
            );
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return options;
}

} // namespace

int main(int argc, char **argv)
{
    try {
        Options options = parse_args(argc, argv);
        ModelInfo model = load_model(options);
        auto batcher = std::make_shared<RuntimeBatcher>(
            options,
            std::move(model)
        );

        signal(SIGINT, handle_signal);
        signal(SIGTERM, handle_signal);
        signal(SIGPIPE, SIG_IGN);
        listen_fd = bind_listener(options.host, options.port);
        std::cerr
            << "ii42-runtime-server listening on "
            << options.host << ':' << options.port
            << " model_id=" << batcher->model().model_id
            << " checkout=" << batcher->model().checkout_signature
            << " precision=" << batcher->model().runtime_precision
            << '\n';

        while (!stop_requested) {
            sockaddr_in client_address;
            socklen_t client_len = sizeof(client_address);
            int client_fd = accept(
                listen_fd,
                reinterpret_cast<sockaddr *>(&client_address),
                &client_len
            );
            if (client_fd < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (stop_requested) {
                    break;
                }
                throw std::runtime_error(
                    "accept failed: " + std::string(std::strerror(errno))
                );
            }
            std::thread(
                handle_connection,
                client_fd,
                batcher,
                options.max_request_bytes
            ).detach();
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ii42-runtime-server: " << error.what() << '\n';
        return 1;
    }
}
