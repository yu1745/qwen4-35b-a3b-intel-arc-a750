#include "resource_monitor.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <linux/perf_event.h>
#include <map>
#include <numeric>
#include <sstream>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace qwen4 {

int telemetry_level() {
    static const int lvl = []() {
        const char * env = std::getenv("QWEN4_TELEMETRY_LEVEL");
        if (!env || !*env) return 2;
        int v = std::atoi(env);
        return std::clamp(v, 0, 3);
    }();
    return lvl;
}

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

std::optional<uint64_t> cpu_time_us() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return std::nullopt;
    return (uint64_t(usage.ru_utime.tv_sec) + usage.ru_stime.tv_sec) * 1000000 +
           usage.ru_utime.tv_usec + usage.ru_stime.tv_usec;
}

std::optional<int64_t> read_i64_file(const fs::path & path) {
    if (path.empty()) return std::nullopt;
    std::ifstream in(path);
    int64_t v = 0;
    if (!(in >> v)) return std::nullopt;
    return v;
}

std::optional<uint64_t> read_u64_file(const fs::path & path) {
    if (path.empty()) return std::nullopt;
    std::ifstream in(path);
    uint64_t v = 0;
    if (!(in >> v)) return std::nullopt;
    return v;
}

std::string read_str_file(const fs::path & path) {
    if (path.empty()) return {};
    std::ifstream in(path);
    std::string s;
    std::getline(in, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

std::optional<int> read_process_threads() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Threads:", 0) == 0) {
            std::istringstream ss(line.substr(8));
            int n = 0;
            if (ss >> n) return n;
        }
    }
    return std::nullopt;
}

std::pair<std::optional<double>, std::optional<double>> read_cpu_freq_mhz() {
    static const long n_cpus = std::max<long>(1, sysconf(_SC_NPROCESSORS_ONLN));
    double cur_sum = 0.0, max_sum = 0.0;
    int cur_n = 0, max_n = 0;
    for (long c = 0; c < n_cpus; ++c) {
        const fs::path base = fs::path("/sys/devices/system/cpu") / ("cpu" + std::to_string(c)) / "cpufreq";
        if (auto v = read_u64_file(base / "scaling_cur_freq")) {
            cur_sum += static_cast<double>(*v) / 1000.0;
            ++cur_n;
        }
        if (auto v = read_u64_file(base / "scaling_max_freq")) {
            max_sum += static_cast<double>(*v) / 1000.0;
            ++max_n;
        }
    }
    return {
        cur_n > 0 ? std::optional<double>(cur_sum / cur_n) : std::nullopt,
        max_n > 0 ? std::optional<double>(max_sum / max_n) : std::nullopt,
    };
}

json memory_sample() {
    std::ifstream mem("/proc/meminfo");
    uint64_t total = 0, available = 0;
    bool has_available = false;
    for (std::string key; mem >> key;) {
        if (key == "MemTotal:") mem >> total;
        if (key == "MemAvailable:") {
            has_available = bool(mem >> available);
            break;
        }
        std::string line;
        std::getline(mem, line);
    }

    std::ifstream statm("/proc/self/statm");
    uint64_t pages = 0, resident = 0;
    const long page_size = sysconf(_SC_PAGESIZE);
    const bool rss_ok = page_size > 0 && (statm >> pages >> resident);
    return {
        {"total_bytes", total ? json(total * 1024) : json(nullptr)},
        {"used_bytes", total && has_available && available <= total ? json((total - available) * 1024) : json(nullptr)},
        {"process_rss_bytes", rss_ok ? json(resident * page_size) : json(nullptr)}
    };
}

std::optional<uint64_t> read_counter(int fd) {
    uint64_t value = 0;
    if (read(fd, &value, sizeof(value)) != sizeof(value)) return std::nullopt;
    return value;
}

std::map<std::string, std::pair<uint64_t, uint64_t>> read_drm_fdinfo_cycles() {
    std::map<std::string, std::pair<uint64_t, uint64_t>> acc;
    std::error_code ec;
    for (fs::directory_iterator it("/proc/self/fdinfo", ec), end; !ec && it != end; it.increment(ec)) {
        std::ifstream in(it->path());
        if (!in) continue;
        std::map<std::string, uint64_t> cyc, tot;
        bool is_drm = false;
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("drm-cycles-", 0) == 0) {
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string eng = line.substr(11, colon - 11);
                uint64_t val = 0;
                std::istringstream ss(line.substr(colon + 1));
                if (ss >> val) {
                    cyc[eng] = val;
                    is_drm = true;
                }
            } else if (line.rfind("drm-total-cycles-", 0) == 0) {
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string eng = line.substr(17, colon - 17);
                uint64_t val = 0;
                std::istringstream ss(line.substr(colon + 1));
                if (ss >> val) {
                    tot[eng] = val;
                    is_drm = true;
                }
            }
        }
        if (!is_drm) continue;
        for (const auto & [eng, c] : cyc) {
            auto tit = tot.find(eng);
            if (tit == tot.end()) continue;
            auto & dst = acc[eng];
            dst.first += c;
            dst.second = std::max(dst.second, tit->second);
        }
    }
    return acc;
}

fs::path find_gpu_sysfs_dir(const std::string & pci_address) {
    std::error_code ec;
    fs::path fallback;
    for (fs::directory_iterator it("/sys/class/drm", ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        const fs::path dev = it->path() / "device";
        if (!fs::exists(dev, ec)) continue;
        const fs::path real_dev = fs::canonical(dev, ec);
        if (ec) continue;
        if (!pci_address.empty() && real_dev.filename().string() == pci_address) {
            return real_dev;
        }
        if (fallback.empty()) fallback = real_dev;
    }
    return fallback;
}

// Arc GPUs sit behind an internal PCIe switch (internal endpoint reports 2.5 GT/s x1).
// Walk up parent PCI bridges to find the actual external PCIe slot link (e.g. 16.0 GT/s x16).
fs::path find_real_pcie_dir(const fs::path & gpu_dev_dir) {
    if (gpu_dev_dir.empty()) return {};
    std::error_code ec;
    fs::path cur = gpu_dev_dir;
    fs::path best = gpu_dev_dir;
    int best_width = 0;
    for (int depth = 0; depth < 5 && !cur.empty(); ++depth) {
        if (fs::exists(cur / "current_link_width", ec)) {
            int w = static_cast<int>(read_i64_file(cur / "current_link_width").value_or(0));
            if (w > best_width) {
                best_width = w;
                best = cur;
            }
            if (w >= 4) break;
        }
        fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return best;
}

} // namespace

ResourceMonitor::ResourceMonitor(const std::string & pci_address, bool use_gpu)
    : level_(telemetry_level()) {
    if (use_gpu) {
        gpu_dev_dir_ = find_gpu_sysfs_dir(pci_address);
        gpu_pcie_dir_ = find_real_pcie_dir(gpu_dev_dir_);
        std::error_code ec;
        if (!gpu_dev_dir_.empty()) {
            const fs::path hwmon_root = gpu_dev_dir_ / "hwmon";
            if (fs::exists(hwmon_root, ec)) {
                for (fs::directory_iterator it(hwmon_root, ec), end; !ec && it != end; it.increment(ec)) {
                    if (it->is_directory(ec)) {
                        hwmon_dir_ = it->path();
                        break;
                    }
                }
            }
            const fs::path xe_freq = gpu_dev_dir_ / "tile0" / "gt0" / "freq0";
            if (fs::exists(xe_freq, ec)) {
                freq_dir_ = xe_freq;
                const fs::path th = xe_freq / "throttle";
                if (fs::exists(th, ec)) throttle_dir_ = th;
            }
        }

        // Try i915 PMU first.
        std::string pci_name = pci_address;
        std::replace(pci_name.begin(), pci_name.end(), ':', '_');
        std::vector<fs::path> devices;
        for (fs::directory_iterator it("/sys/bus/event_source/devices", ec), end;
             !ec && it != end; it.increment(ec)) {
            const auto name = it->path().filename().string();
            if (name == "i915" || name.starts_with("i915_")) devices.push_back(it->path());
        }
        const auto selected = std::find_if(devices.begin(), devices.end(), [&](const auto & device) {
            return device.filename().string() == "i915_" + pci_name;
        });
        const bool single = devices.size() == 1 && (pci_name.empty() || devices.front().filename() == "i915");
        if (selected != devices.end() || single) {
            const auto device = selected == devices.end() ? devices.front() : *selected;
            uint32_t type = 0;
            if (std::ifstream(device / "type") >> type) {
                const auto events = device / "events";
                for (fs::directory_iterator it(events, ec), end; !ec && it != end; it.increment(ec)) {
                    auto name = it->path().filename().string();
                    if (!name.ends_with("-busy")) continue;
                    std::string config, unit;
                    if (!(std::ifstream(it->path()) >> config) ||
                        !(std::ifstream(events / (name + ".unit")) >> unit) ||
                        !config.starts_with("config=") || unit != "ns") continue;
                    char * end_ptr = nullptr;
                    const char * value = config.c_str() + 7;
                    const auto event = std::strtoull(value, &end_ptr, 0);
                    if (end_ptr == value || *end_ptr != '\0') continue;
                    perf_event_attr attr{};
                    attr.size = sizeof(attr);
                    attr.type = type;
                    attr.config = event;
                    const int fd = static_cast<int>(syscall(SYS_perf_event_open, &attr, -1, 0, -1, PERF_FLAG_FD_CLOEXEC));
                    if (fd >= 0) {
                        name.resize(name.size() - 5);
                        engines_.push_back({std::move(name), fd, read_counter(fd)});
                    }
                }
            }
        }
        if (engines_.empty()) use_drm_fdinfo_ = true;
    }

    // Initial synchronous sample so first snapshot() is immediately populated.
    {
        std::lock_guard lock(mutex_);
        sample_ = sample_locked();
    }

    if (level_ >= 1) {
        bg_thread_ = std::thread(&ResourceMonitor::bg_loop, this);
    }
}

ResourceMonitor::~ResourceMonitor() {
    stop_.store(true, std::memory_order_release);
    cv_.notify_all();
    if (bg_thread_.joinable()) bg_thread_.join();
    for (const auto & engine : engines_) close(engine.fd);
}

void ResourceMonitor::bg_loop() {
    const int interval_ms = (level_ >= 3) ? 200 : (level_ == 2 ? 500 : 1000);
    std::unique_lock lock(mutex_);
    while (!stop_.load(std::memory_order_acquire)) {
        cv_.wait_for(lock, std::chrono::milliseconds(interval_ms),
                     [&] { return stop_.load(std::memory_order_acquire); });
        if (stop_.load(std::memory_order_acquire)) break;
        const auto t0 = Clock::now();
        sample_ = sample_locked();
        const auto us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
        sample_count_.fetch_add(1, std::memory_order_relaxed);
        sample_total_us_.fetch_add(us, std::memory_order_relaxed);

        if (rec_active_ && level_ >= 2 && rec_points_.size() < 120) {
            const double now_mono = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
            const auto & hw = sample_["gpu_hw"];
            const auto & eng = sample_["gpu_engines"];
            const auto & cpu = sample_["cpu"];
            rec_points_.push_back({
                {"t_ms", std::max(0.0, (now_mono - rec_start_mono_s_) * 1000.0)},
                {"gpu_power_w", hw.contains("power_w") ? hw["power_w"] : json(nullptr)},
                {"gpu_freq_mhz", hw.contains("freq_mhz") ? hw["freq_mhz"] : json(nullptr)},
                {"gpu_temp_pkg_c", hw.contains("temp_pkg_c") ? hw["temp_pkg_c"] : json(nullptr)},
                {"gpu_ccs", eng.contains("ccs") ? eng["ccs"] : json(nullptr)},
                {"gpu_bcs", eng.contains("bcs") ? eng["bcs"] : json(nullptr)},
                {"cpu_host_pct", cpu.contains("host_percent") ? cpu["host_percent"] : json(nullptr)},
                {"cpu_proc_cores", cpu.contains("process_cores") ? cpu["process_cores"] : json(nullptr)},
            });
        }
    }
}

nlohmann::json ResourceMonitor::snapshot() {
    std::lock_guard lock(mutex_);
    if (level_ == 0) {
        const auto now = Clock::now();
        if (sampled_at_ == Clock::time_point{} || now - sampled_at_ >= std::chrono::milliseconds(500)) {
            sample_ = sample_locked();
        }
    }
    return sample_;
}

void ResourceMonitor::begin_request_trace(double start_mono_s) {
    if (level_ < 2) return;
    std::lock_guard lock(mutex_);
    rec_active_ = true;
    rec_start_mono_s_ = start_mono_s;
    rec_points_.clear();
    rec_points_.reserve(32);
}

nlohmann::json ResourceMonitor::finish_request_trace() {
    std::lock_guard lock(mutex_);
    rec_active_ = false;
    json pts = json::array();
    for (auto & p : rec_points_) pts.push_back(std::move(p));
    rec_points_.clear();
    return pts;
}

double ResourceMonitor::avg_sample_us() const {
    const uint64_t n = sample_count_.load(std::memory_order_relaxed);
    return n > 0 ? static_cast<double>(sample_total_us_.load(std::memory_order_relaxed)) / n : 0.0;
}

nlohmann::json ResourceMonitor::sample_locked() {
    const auto now = Clock::now();
    const auto elapsed_us = std::chrono::duration<double, std::micro>(now - sampled_at_).count();
    const bool has_previous = sampled_at_ != Clock::time_point{};

    json host_cpu = nullptr, process_cores = nullptr, process_percent = nullptr;
    static const long n_cpus = std::max<long>(1, sysconf(_SC_NPROCESSORS_ONLN));
    std::ifstream stat("/proc/stat");
    std::string label;
    std::array<uint64_t, 8> ticks{};
    if (stat >> label && label == "cpu" &&
        std::all_of(ticks.begin(), ticks.end(), [&](auto & tick) { return bool(stat >> tick); })) {
        const auto total = std::accumulate(ticks.begin(), ticks.end(), uint64_t{0});
        const auto idle = ticks[3] + ticks[4];
        if (cpu_total_ && cpu_idle_ && total > *cpu_total_ && idle >= *cpu_idle_) {
            host_cpu = std::clamp(100.0 - 100.0 * (idle - *cpu_idle_) / (total - *cpu_total_), 0.0, 100.0);
        }
        cpu_total_ = total;
        cpu_idle_ = idle;
    }
    const auto process = cpu_time_us();
    if (has_previous && process_cpu_ && process && *process >= *process_cpu_ && elapsed_us > 1.0) {
        double cores = (*process - *process_cpu_) / elapsed_us;
        process_cores = cores;
        process_percent = std::clamp(100.0 * cores / static_cast<double>(n_cpus), 0.0, 100.0);
    }
    process_cpu_ = process;

    auto [cpu_freq_mhz, cpu_freq_max_mhz] = read_cpu_freq_mhz();
    auto proc_threads = read_process_threads();

    json gpu_engines = json::object();
    if (!engines_.empty()) {
        const auto elapsed_ns = std::chrono::duration<double, std::nano>(now - sampled_at_).count();
        for (auto & engine : engines_) {
            const auto current = read_counter(engine.fd);
            if (has_previous && engine.previous && current && *current >= *engine.previous && elapsed_ns > 0.0) {
                gpu_engines[engine.name] = std::clamp(100.0 * (*current - *engine.previous) / elapsed_ns, 0.0, 100.0);
            } else {
                gpu_engines[engine.name] = nullptr;
            }
            engine.previous = current;
        }
    } else if (use_drm_fdinfo_) {
        const auto cur_fd = read_drm_fdinfo_cycles();
        for (const auto & [eng, ct] : cur_fd) {
            auto & prev = fd_engines_[eng];
            if (prev.valid && ct.first >= prev.cycles && ct.second > prev.total) {
                const double pct = 100.0 * double(ct.first - prev.cycles) / double(ct.second - prev.total);
                gpu_engines[eng] = std::clamp(pct, 0.0, 100.0);
            } else {
                gpu_engines[eng] = nullptr;
            }
            prev.cycles = ct.first;
            prev.total = ct.second;
            prev.valid = true;
        }
    }

    // Hardware telemetry (hwmon, GT frequency, throttle reasons, PCIe link)
    json gpu_hw = json::object();
    if (!hwmon_dir_.empty()) {
        std::error_code ec;
        for (fs::directory_iterator it(hwmon_dir_, ec), end; !ec && it != end; it.increment(ec)) {
            const auto fname = it->path().filename().string();
            if (fname.rfind("temp", 0) == 0 && fname.ends_with("_input")) {
                const auto prefix = fname.substr(0, fname.size() - 6);
                const auto lbl = read_str_file(hwmon_dir_ / (prefix + "_label"));
                if (auto val = read_i64_file(it->path())) {
                    const double deg_c = double(*val) / 1000.0;
                    if (lbl == "pkg") gpu_hw["temp_pkg_c"] = deg_c;
                    else if (lbl == "vram") gpu_hw["temp_vram_c"] = deg_c;
                    else if (!gpu_hw.contains("temp_pkg_c")) gpu_hw["temp_pkg_c"] = deg_c;
                }
            } else if (fname.rfind("fan", 0) == 0 && fname.ends_with("_input")) {
                if (auto val = read_i64_file(it->path())) gpu_hw["fan_rpm"] = *val;
            } else if (fname == "power1_cap") {
                if (auto val = read_u64_file(it->path())) gpu_hw["power_cap_w"] = double(*val) / 1e6;
            } else if (fname == "energy1_input") {
                if (auto val = read_u64_file(it->path())) {
                    if (has_previous && prev_energy_uj_ && *val >= *prev_energy_uj_ && elapsed_us > 1000.0) {
                        gpu_hw["power_w"] = double(*val - *prev_energy_uj_) / elapsed_us;
                    } else if (sample_.contains("gpu_hw") && sample_["gpu_hw"].contains("power_w")) {
                        gpu_hw["power_w"] = sample_["gpu_hw"]["power_w"];
                    }
                    prev_energy_uj_ = *val;
                }
            }
        }
    }
    if (!freq_dir_.empty()) {
        if (auto act = read_i64_file(freq_dir_ / "act_freq")) gpu_hw["freq_mhz"] = *act;
        else if (auto cur = read_i64_file(freq_dir_ / "cur_freq")) gpu_hw["freq_mhz"] = *cur;
        if (auto mx = read_i64_file(freq_dir_ / "max_freq")) gpu_hw["freq_max_mhz"] = *mx;
    }

    // Throttle status (hardware measured via xe throttle sysfs)
    if (!throttle_dir_.empty()) {
        json th = json::object();
        auto st = read_i64_file(throttle_dir_ / "status");
        th["throttled"] = st ? json(*st != 0) : json(nullptr);
        auto add_r = [&](const char * k, const char * file) {
            if (auto v = read_i64_file(throttle_dir_ / file)) th[k] = (*v != 0);
        };
        add_r("pl1", "reason_pl1");
        add_r("pl2", "reason_pl2");
        add_r("pl4", "reason_pl4");
        add_r("thermal", "reason_thermal");
        add_r("prochot", "reason_prochot");
        add_r("vr_tdc", "reason_vr_tdc");
        add_r("vr_thermalert", "reason_vr_thermalert");
        gpu_hw["throttle"] = std::move(th);
    } else {
        gpu_hw["throttle"] = nullptr;
    }

    // PCIe link status (hardware measured from upstream external PCIe port)
    json pcie = json::object();
    if (!gpu_pcie_dir_.empty()) {
        const auto cur_spd = read_str_file(gpu_pcie_dir_ / "current_link_speed");
        const auto max_spd = read_str_file(gpu_pcie_dir_ / "max_link_speed");
        const auto cur_w = read_i64_file(gpu_pcie_dir_ / "current_link_width");
        const auto max_w = read_i64_file(gpu_pcie_dir_ / "max_link_width");
        pcie["current_speed"] = cur_spd.empty() ? json(nullptr) : json(cur_spd);
        pcie["current_width"] = cur_w ? json(*cur_w) : json(nullptr);
        pcie["max_speed"] = max_spd.empty() ? json(nullptr) : json(max_spd);
        pcie["max_width"] = max_w ? json(*max_w) : json(nullptr);
        pcie["pci_port"] = gpu_pcie_dir_.filename().string();
    } else {
        pcie["current_speed"] = nullptr;
        pcie["current_width"] = nullptr;
        pcie["max_speed"] = nullptr;
        pcie["max_width"] = nullptr;
    }

    sampled_at_ = now;
    return {
        {"cpu", {
            {"host_percent", host_cpu},
            {"process_cores", process_cores},
            {"process_percent", process_percent},
            {"online_cores", n_cpus},
            {"freq_mhz", cpu_freq_mhz ? json(*cpu_freq_mhz) : json(nullptr)},
            {"freq_max_mhz", cpu_freq_max_mhz ? json(*cpu_freq_max_mhz) : json(nullptr)},
            {"process_threads", proc_threads ? json(*proc_threads) : json(nullptr)},
        }},
        {"memory", memory_sample()},
        {"gpu_engines", gpu_engines},
        {"gpu_hw", gpu_hw},
        {"pcie", pcie},
        {"telemetry", {
            {"level", level_},
            {"avg_sample_us", avg_sample_us()},
        }},
    };
}

} // namespace qwen4
