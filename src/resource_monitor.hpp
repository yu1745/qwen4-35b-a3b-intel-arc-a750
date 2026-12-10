#pragma once

#include "nlohmann/json.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace qwen4 {

// Telemetry verbosity level (QWEN4_TELEMETRY_LEVEL):
// 0 = off (no background sampling / minimal overhead)
// 1 = basic (summary counters only, no per-request timeseries)
// 2 = detailed (default: 500ms async sampler + per-request timeseries)
// 3 = trace (200ms async sampler + denser timeseries)
int telemetry_level();

class ResourceMonitor {
public:
    explicit ResourceMonitor(const std::string & gpu_pci_address, bool use_gpu);
    ~ResourceMonitor();
    ResourceMonitor(const ResourceMonitor &) = delete;
    ResourceMonitor & operator=(const ResourceMonitor &) = delete;

    // Non-blocking snapshot from background async sampler (or on-demand if level==0).
    nlohmann::json snapshot();

    // Begin/finish recording lightweight hardware timeseries during a request.
    void begin_request_trace(double start_mono_s);
    nlohmann::json finish_request_trace();

    // Measure sampler overhead (average microseconds per sample).
    double avg_sample_us() const;

private:
    using Clock = std::chrono::steady_clock;
    struct Engine {
        std::string name;
        int fd;
        std::optional<uint64_t> previous;
    };
    struct FdEnginePrev {
        uint64_t cycles = 0;
        uint64_t total = 0;
        bool valid = false;
    };

    nlohmann::json sample_locked();
    void bg_loop();

    std::mutex mutex_;
    Clock::time_point sampled_at_{};
    std::optional<uint64_t> cpu_total_, cpu_idle_, process_cpu_;
    std::vector<Engine> engines_;
    bool use_drm_fdinfo_ = false;
    std::map<std::string, FdEnginePrev> fd_engines_;
    std::filesystem::path gpu_dev_dir_;
    std::filesystem::path gpu_pcie_dir_;
    std::filesystem::path hwmon_dir_;
    std::filesystem::path freq_dir_;
    std::filesystem::path throttle_dir_;
    std::optional<uint64_t> prev_energy_uj_;
    nlohmann::json sample_;

    // Background async sampler
    int level_ = 2;
    std::atomic<bool> stop_{false};
    std::condition_variable cv_;
    std::thread bg_thread_;
    std::atomic<uint64_t> sample_count_{0};
    std::atomic<uint64_t> sample_total_us_{0};

    // Active request timeseries recording
    bool rec_active_ = false;
    double rec_start_mono_s_ = 0.0;
    std::vector<nlohmann::json> rec_points_;
};

} // namespace qwen4
