#include "request_store.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace qwen4 {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool contains_ci(const std::string & haystack, const std::string & needle_lower) {
    if (needle_lower.empty()) return true;
    return to_lower_ascii(haystack).find(needle_lower) != std::string::npos;
}

} // namespace

std::string RequestStore::sanitize_id(const std::string & id) {
    std::string out;
    out.reserve(id.size());
    for (char c : id) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') out.push_back(c);
        else out.push_back('_');
    }
    if (out.empty()) out = "req";
    return out;
}

fs::path RequestStore::detail_path(const std::string & id) const {
    return details_dir_ / (sanitize_id(id) + ".json");
}

RequestStore::RequestStore(const RequestStoreOptions & opts) : opts_(opts) {
    if (!opts_.enabled || opts_.dir.empty()) return;
    dir_ = fs::path(opts_.dir);
    details_dir_ = dir_ / "details";
    index_path_ = dir_ / "index.jsonl";
    std::error_code ec;
    fs::create_directories(details_dir_, ec);
    if (ec) {
        std::fprintf(stderr, "[request_store] WARN: cannot create %s: %s (persistence disabled)\n",
                     details_dir_.c_str(), ec.message().c_str());
        return;
    }
    enabled_ = true;
    load_index();
    writer_thread_ = std::thread(&RequestStore::writer_loop, this);
    std::fprintf(stderr, "[request_store] initialized dir=%s loaded=%zu bytes=%.2f MiB (max_count=%zu max_mb=%zu)\n",
                 dir_.c_str(), index_.size(), total_detail_bytes_ / (1024.0 * 1024.0),
                 opts_.max_count, opts_.max_bytes / (1024 * 1024));
}

RequestStore::~RequestStore() {
    if (!enabled_) return;
    stop_.store(true, std::memory_order_release);
    queue_cv_.notify_all();
    if (writer_thread_.joinable()) writer_thread_.join();
}

void RequestStore::load_index() {
    std::lock_guard lk(index_mutex_);
    index_.clear();
    total_detail_bytes_ = 0;

    std::ifstream in(index_path_);
    if (!in) return;
    std::string line;
    std::vector<IndexEntry> loaded;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try {
            json j = json::parse(line);
            if (!j.is_object() || !j.contains("id") || !j["id"].is_string()) continue;
            const std::string id = j["id"].get<std::string>();
            std::error_code ec;
            const auto dp = detail_path(id);
            size_t sz = 0;
            if (fs::exists(dp, ec)) {
                sz = static_cast<size_t>(fs::file_size(dp, ec));
            }
            loaded.push_back({id, std::move(j), sz});
            total_detail_bytes_ += sz;
        } catch (...) {
            // Skip malformed line on crash recovery
        }
    }
    // index.jsonl is append-ordered (oldest first); store newest first in memory.
    for (auto it = loaded.rbegin(); it != loaded.rend(); ++it) {
        index_.push_back(std::move(*it));
    }
    prune_if_needed_locked();
}

void RequestStore::enqueue(json summary, json detail) {
    if (!enabled_) return;
    if (!summary.is_object() || !summary.contains("id") || !summary["id"].is_string()) return;
    PendingItem item;
    item.id = summary["id"].get<std::string>();
    item.summary = std::move(summary);
    item.detail = std::move(detail);
    {
        std::lock_guard lk(queue_mutex_);
        pending_.push_back(std::move(item));
    }
    queue_cv_.notify_one();
}

void RequestStore::flush() {
    if (!enabled_) return;
    std::vector<PendingItem> batch;
    {
        std::lock_guard lk(queue_mutex_);
        batch.swap(pending_);
    }
    if (!batch.empty()) flush_batch(batch);
}

void RequestStore::writer_loop() {
    while (true) {
        std::vector<PendingItem> batch;
        {
            std::unique_lock lk(queue_mutex_);
            queue_cv_.wait_for(lk, std::chrono::milliseconds(250), [&] {
                return stop_.load(std::memory_order_acquire) || pending_.size() >= 8;
            });
            if (!pending_.empty()) batch.swap(pending_);
            else if (stop_.load(std::memory_order_acquire)) break;
        }
        if (!batch.empty()) flush_batch(batch);
    }
}

void RequestStore::flush_batch(std::vector<PendingItem> & batch) {
    const auto t0 = std::chrono::steady_clock::now();
    std::ofstream idx_out(index_path_, std::ios::app);
    bool pruned = false;

    std::lock_guard lk(index_mutex_);
    for (auto & item : batch) {
        const auto dp = detail_path(item.id);
        const auto tmp = dp.string() + ".tmp";
        size_t written_bytes = 0;
        {
            std::string serialized = item.detail.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
            written_bytes = serialized.size();
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (out) {
                out.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
                out.flush();
            }
        }
        std::error_code ec;
        fs::rename(tmp, dp, ec);

        if (idx_out) {
            idx_out << item.summary.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        }
        // Replace existing entry with same id if present, otherwise push front.
        auto it = std::find_if(index_.begin(), index_.end(), [&](const IndexEntry & e) {
            return e.id == item.id;
        });
        if (it != index_.end()) {
            total_detail_bytes_ -= it->detail_bytes;
            it->summary = std::move(item.summary);
            it->detail_bytes = written_bytes;
            total_detail_bytes_ += written_bytes;
        } else {
            index_.push_front({item.id, std::move(item.summary), written_bytes});
            total_detail_bytes_ += written_bytes;
        }
    }
    if (idx_out) idx_out.flush();

    const size_t before = index_.size();
    prune_if_needed_locked();
    if (index_.size() != before) pruned = true;
    (void)pruned;

    const auto us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    flush_count_.fetch_add(1, std::memory_order_relaxed);
    flush_total_us_.fetch_add(us, std::memory_order_relaxed);
}

void RequestStore::prune_if_needed_locked() {
    bool changed = false;
    while (!index_.empty() &&
           (index_.size() > opts_.max_count ||
            (opts_.max_bytes > 0 && total_detail_bytes_ > opts_.max_bytes && index_.size() > 1))) {
        const auto & oldest = index_.back();
        std::error_code ec;
        fs::remove(detail_path(oldest.id), ec);
        total_detail_bytes_ = (total_detail_bytes_ >= oldest.detail_bytes)
            ? (total_detail_bytes_ - oldest.detail_bytes) : 0;
        index_.pop_back();
        changed = true;
    }
    if (changed) rewrite_index_locked();
}

void RequestStore::rewrite_index_locked() {
    const auto tmp = index_path_.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return;
        // Write oldest first so subsequent appends remain chronological
        for (auto it = index_.rbegin(); it != index_.rend(); ++it) {
            out << it->summary.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        }
        out.flush();
    }
    std::error_code ec;
    fs::rename(tmp, index_path_, ec);
}

RequestStore::QueryResult RequestStore::query(size_t offset, size_t limit,
                                              const std::string & state_filter,
                                              const std::string & search_q) const {
    QueryResult res;
    if (!enabled_) return res;
    const std::string q_lower = to_lower_ascii(search_q);
    std::lock_guard lk(index_mutex_);
    res.storage_bytes = total_detail_bytes_;
    size_t matched = 0;
    for (const auto & e : index_) {
        if (!state_filter.empty() && state_filter != "all") {
            const auto st = e.summary.value("state", std::string{});
            if (st != state_filter) continue;
        }
        if (!q_lower.empty()) {
            const auto id = e.summary.value("id", std::string{});
            const auto model = e.summary.value("model_name", std::string{});
            const auto path = e.summary.value("path", std::string{});
            const auto preview = e.summary.value("input_preview", std::string{});
            if (!contains_ci(id, q_lower) && !contains_ci(model, q_lower) &&
                !contains_ci(path, q_lower) && !contains_ci(preview, q_lower)) {
                continue;
            }
        }
        if (matched >= offset && res.items.size() < limit) {
            res.items.push_back(e.summary);
        }
        ++matched;
    }
    res.total = matched;
    return res;
}

std::optional<json> RequestStore::get_detail(const std::string & id) const {
    if (!enabled_) return std::nullopt;
    // Check pending queue first (in case requested right after finish before 250ms flush)
    {
        std::lock_guard lk(queue_mutex_);
        for (auto it = pending_.rbegin(); it != pending_.rend(); ++it) {
            if (it->id == id) return it->detail;
        }
    }
    const auto dp = detail_path(id);
    std::ifstream in(dp);
    if (!in) return std::nullopt;
    try {
        return json::parse(in);
    } catch (...) {
        return std::nullopt;
    }
}

size_t RequestStore::persisted_count() const {
    std::lock_guard lk(index_mutex_);
    return index_.size();
}

size_t RequestStore::storage_bytes() const {
    std::lock_guard lk(index_mutex_);
    return total_detail_bytes_;
}

double RequestStore::avg_flush_ms() const {
    const uint64_t n = flush_count_.load(std::memory_order_relaxed);
    return n > 0 ? (static_cast<double>(flush_total_us_.load(std::memory_order_relaxed)) / n) / 1000.0 : 0.0;
}

} // namespace qwen4
