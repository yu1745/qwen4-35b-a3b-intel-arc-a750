#pragma once

#include "nlohmann/json.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace qwen4 {

struct RequestStoreOptions {
    std::string dir;              // Storage directory (default: /mnt/models/linux/cache/qwen4/requests)
    size_t max_count = 500;       // Max persisted requests before pruning oldest
    size_t max_bytes = 256ull * 1024 * 1024; // Max total bytes on disk (default 256 MiB)
    bool enabled = true;
};

class RequestStore {
public:
    explicit RequestStore(const RequestStoreOptions & opts);
    ~RequestStore();
    RequestStore(const RequestStore &) = delete;
    RequestStore & operator=(const RequestStore &) = delete;

    bool is_enabled() const { return enabled_; }
    std::string dir() const { return dir_.string(); }

    // Enqueue a completed/cancelled/errored request for async batch persistence.
    // Non-blocking (microseconds on inference thread).
    void enqueue(nlohmann::json summary, nlohmann::json detail);

    // Query persisted summaries (newest first), with optional state & substring filter + pagination.
    struct QueryResult {
        size_t total = 0;
        size_t storage_bytes = 0;
        std::vector<nlohmann::json> items;
    };
    QueryResult query(size_t offset, size_t limit,
                      const std::string & state_filter,
                      const std::string & search_q) const;

    // Load full detail JSON by request id from disk (or pending queue).
    std::optional<nlohmann::json> get_detail(const std::string & id) const;

    // Storage metrics for /metrics and /api/requests
    size_t persisted_count() const;
    size_t storage_bytes() const;
    double avg_flush_ms() const;

    // Force flush pending writes (called on shutdown).
    void flush();

private:
    struct PendingItem {
        std::string id;
        nlohmann::json summary;
        nlohmann::json detail;
    };
    struct IndexEntry {
        std::string id;
        nlohmann::json summary;
        size_t detail_bytes = 0;
    };

    static std::string sanitize_id(const std::string & id);
    std::filesystem::path detail_path(const std::string & id) const;
    void load_index();
    void writer_loop();
    void flush_batch(std::vector<PendingItem> & batch);
    void prune_if_needed_locked();
    void rewrite_index_locked();

    RequestStoreOptions opts_;
    std::filesystem::path dir_;
    std::filesystem::path details_dir_;
    std::filesystem::path index_path_;
    bool enabled_ = false;

    mutable std::mutex index_mutex_;
    std::deque<IndexEntry> index_; // newest first
    size_t total_detail_bytes_ = 0;

    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::vector<PendingItem> pending_;
    std::atomic<bool> stop_{false};
    std::thread writer_thread_;

    std::atomic<uint64_t> flush_count_{0};
    std::atomic<uint64_t> flush_total_us_{0};
};

} // namespace qwen4
