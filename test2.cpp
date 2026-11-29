#include <iostream>
#include <iomanip>
#include <cstdint>
#include <cstdlib>
#include <cerrno>
#include <chrono>
#include <algorithm>
#include <limits>
#include <vector>
#include <thread>
#include <atomic>
#include <string>

#if defined(_MSC_VER)
#include <intrin.h>
#define COMPILER_BARRIER() _ReadWriteBarrier()
#else
#define COMPILER_BARRIER() __asm__ volatile("" ::: "memory")
#endif

#include "cldiff.h"

static_assert((CLDIFF_H_V2_BLOCK_SIZE& (CLDIFF_H_V2_BLOCK_SIZE - 1)) == 0,
    "CLDIFF_H_V2_BLOCK_SIZE must be a power of 2.");

#define NOMINMAX
#include <windows.h>

inline std::vector<DWORD_PTR> get_available_cpus() {
    std::vector<DWORD_PTR> cpus;
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0) {
        for (unsigned int bit = 0; bit < sizeof(DWORD_PTR) * 8; ++bit) {
            DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << bit);
            if (proc_mask & mask) {
                cpus.push_back(mask);
            }
        }
    }
    return cpus;
}

inline void configure_process() {
    HANDLE hProc = GetCurrentProcess();
    SetPriorityClass(hProc, ABOVE_NORMAL_PRIORITY_CLASS);

    PROCESS_POWER_THROTTLING_STATE pt{};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    pt.StateMask = 0;
    SetProcessInformation(hProc, ProcessPowerThrottling, &pt, sizeof(pt));

    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}

inline void configure_worker_thread(unsigned int thread_idx, unsigned int num_threads,
    const std::vector<DWORD_PTR>& avail_cpus) {
    HANDLE hThread = GetCurrentThread();
    if (!avail_cpus.empty() && avail_cpus.size() <= sizeof(DWORD_PTR) * 8) {
        const size_t slot = (num_threads == 1 && avail_cpus.size() > 2)
            ? 2
            : (thread_idx % avail_cpus.size());
        if (SetThreadAffinityMask(hThread, avail_cpus[slot]) == 0) {
            // continue
        }
    }
    SetThreadPriority(hThread, THREAD_PRIORITY_ABOVE_NORMAL);
}

inline bool selftest_v2_overwrite_contract() {
    alignas(64) uint64_t buf_a[CLDIFF_H_V2_BLOCK_SIZE];
    alignas(64) uint64_t buf_b[CLDIFF_H_V2_BLOCK_SIZE];
    for (size_t i = 0; i < CLDIFF_H_V2_BLOCK_SIZE; ++i) {
        buf_a[i] = 0xAAAAAAAAAAAAAAAAULL;
        buf_b[i] = 0x5555555555555555ULL;
    }
    uint64_t p1 = 1, g1 = 2, w1 = 3, x1 = 4;
    uint64_t p2 = 1, g2 = 2, w2 = 3, x2 = 4;
    cldiffv2_fast(&p1, &g1, &w1, &x1, buf_a);
    cldiffv2_fast(&p2, &g2, &w2, &x2, buf_b);
    for (size_t i = 0; i < CLDIFF_H_V2_BLOCK_SIZE; ++i) {
        if (buf_a[i] != buf_b[i]) return false;
    }
    return true;
}

struct alignas(64) ThreadCounter {
    std::atomic<uint64_t> bytes{ 0 };
    double net_elapsed_sec = 0.0;
    uint64_t sink = 0;
};

struct alignas(64) V2Generator {
    uint64_t p, g, w, x;
    size_t idx = 0;
    alignas(64) uint64_t block[CLDIFF_H_V2_BLOCK_SIZE];

    V2Generator(uint64_t p_, uint64_t g_, uint64_t w_, uint64_t x_) noexcept
        : p(p_), g(g_), w(w_), x(x_), idx(0), block{} {}

    inline uint64_t operator()() noexcept {
        uint64_t tp = p, tg = g, tw = w, tx = x;
        cldiffv2_fast(&tp, &tg, &tw, &tx, block);
        p = tp; g = tg; w = tw; x = tx;
        COMPILER_BARRIER();
        return block[(idx++) & (CLDIFF_H_V2_BLOCK_SIZE - 1)];
    }
};

template <size_t StepElements = 1, typename ThreadFactory>
void run_benchmark(const std::string& title, ThreadFactory make_generator,
    unsigned int num_threads, int duration_sec,
    const std::vector<DWORD_PTR>& avail_cpus) {
    std::cout << "\n====================================================================\n";
    std::cout << "Тест: " << title << " (" << num_threads << " поток(ов), " << duration_sec << " с)\n";
    std::cout << "====================================================================\n";

    std::atomic<unsigned int> ready_count{ 0 };
    std::atomic<bool> start_flag{ false };
    std::atomic<bool> stop_flag{ false };
    std::vector<ThreadCounter> counters(num_threads);

    const uint64_t BATCH_STEPS = ((1000000 / StepElements) & ~3ULL) ? ((1000000 / StepElements) & ~3ULL) : 4;
    const int WARMUP_STEPS = static_cast<int>(50000 / StepElements) + 1;
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (unsigned int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            configure_worker_thread(t, num_threads, avail_cpus);
            auto gen_step = make_generator(t);
            uint64_t sink = 0;
            auto warmup_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (std::chrono::steady_clock::now() < warmup_end) {
                for (int i = 0; i < WARMUP_STEPS; ++i) {
                    sink ^= gen_step();
                }
            }
            ready_count.fetch_add(1, std::memory_order_release);
            while (!start_flag.load(std::memory_order_acquire)) {
                for (int i = 0; i < 64; ++i) {
                    sink ^= gen_step();
                }
            }
            auto t_start = std::chrono::steady_clock::now();
            uint64_t local_bytes = 0;
            while (!stop_flag.load(std::memory_order_relaxed)) {
                for (uint64_t i = 0; i < BATCH_STEPS; i += 4) {
                    sink ^= gen_step();
                    sink ^= gen_step();
                    sink ^= gen_step();
                    sink ^= gen_step();
                }
                local_bytes += BATCH_STEPS * StepElements * sizeof(uint64_t);
                counters[t].bytes.store(local_bytes, std::memory_order_relaxed);
            }
            auto t_end = std::chrono::steady_clock::now();
            counters[t].net_elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
            counters[t].sink = sink;
            });
    }
    while (ready_count.load(std::memory_order_acquire) < num_threads) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    double min_gbps = std::numeric_limits<double>::max();
    double max_gbps = 0.0;
    uint64_t prev_total_bytes = 0;
    auto wall_start = std::chrono::steady_clock::now();
    auto step_start = wall_start;
    start_flag.store(true, std::memory_order_release);
    for (int sec = 0; sec < duration_sec; ++sec) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - step_start).count();
        uint64_t current_total_bytes = 0;
        for (unsigned int t = 0; t < num_threads; ++t) {
            current_total_bytes += counters[t].bytes.load(std::memory_order_relaxed);
        }
        uint64_t step_bytes = current_total_bytes - prev_total_bytes;
        double gbps = (elapsed > 0.0) ? ((static_cast<double>(step_bytes) / 1e9) / elapsed) : 0.0;
        min_gbps = std::min(min_gbps, gbps);
        max_gbps = std::max(max_gbps, gbps);
        prev_total_bytes = current_total_bytes;
        step_start = now;
        std::cout << "\rПрогресс: " << (sec + 1) << "/" << duration_sec
            << " с | Текущая скорость (output-equiv.): " << std::fixed << std::setprecision(3)
            << gbps << " ГБ/с   " << std::flush;
    }
    stop_flag.store(true, std::memory_order_release);
    for (auto& w : workers) {
        w.join();
    }
    auto wall_end = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();

    uint64_t final_bytes = 0;
    uint64_t final_sink = 0;
    double max_thread_time = 0.0;
    for (unsigned int t = 0; t < num_threads; ++t) {
        final_bytes += counters[t].bytes.load(std::memory_order_relaxed);
        final_sink ^= counters[t].sink;
        max_thread_time = std::max(max_thread_time, counters[t].net_elapsed_sec);
    }
    const uint64_t total_words = final_bytes / sizeof(uint64_t);
    const uint64_t total_calls = total_words / StepElements;
    const double avg_gbps = (static_cast<double>(final_bytes) / 1e9) / wall_sec;
    const double avg_mwords = (static_cast<double>(total_words) / 1e6) / wall_sec;
    const double avg_mcalls = (static_cast<double>(total_calls) / 1e6) / wall_sec;
    std::cout << "\n\n--- Итоги: " << title << " (" << num_threads << " п., общее время "
        << std::fixed << std::setprecision(3) << wall_sec << " с, макс. поток " << max_thread_time << " с) ---\n";
    std::cout << "Эквивалентный объём выхода: " << (static_cast<double>(final_bytes) / 1e9) << " ГБ ("
        << total_words << " 64-битных слов)\n";
    std::cout << "Минимальная скорость (1с):  " << (min_gbps == std::numeric_limits<double>::max() ? 0.0 : min_gbps) << " ГБ/с\n";
    std::cout << "Средняя скорость (выход):   " << avg_gbps << " ГБ/с (" << avg_mwords << " млн слов/с | "
        << avg_mcalls << " млн вызовов/с)\n";
    std::cout << "Максимальная скорость (1с): " << max_gbps << " ГБ/с\n";
    std::cout << "Контрольная сумма (sink):   0x" << std::hex << final_sink << std::dec << "\n";
}

static bool parse_u64_arg(const char* str, uint64_t& out) {
    if (!str || *str == '\0') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(str, &end, 0);
    if (errno != 0 || end == str || *end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

static bool parse_pos_int_arg(const char* str, int& out) {
    if (!str || *str == '\0') return false;
    errno = 0;
    char* end = nullptr;
    long val = std::strtol(str, &end, 10);
    if (errno != 0 || end == str || *end != '\0' || val <= 0 || val > 86400) return false;
    out = static_cast<int>(val);
    return true;
}

int main(int argc, char* argv[]) {
    SetConsoleOutputCP(CP_UTF8);

    if (!selftest_v2_overwrite_contract()) {
        std::cerr << "ОШИБКА: cldiffv2_fast не прошёл проверку полной перезаписи блока!\n";
        return 2;
    }

    uint64_t base_p = 0xDEADDEADDEADDEADULL;
    uint64_t base_g = 0xCAFEABCDDEAD1234ULL;
    uint64_t base_w = 0xDEAD1234CAFEABCDULL;
    uint64_t base_x = 0xCAFEDEAD1234ABCDULL;
    int duration = 15;

    std::vector<DWORD_PTR> avail_cpus = get_available_cpus();
    unsigned int max_threads = !avail_cpus.empty()
        ? static_cast<unsigned int>(avail_cpus.size())
        : std::thread::hardware_concurrency();
    if (max_threads == 0) max_threads = 4;

    if ((argc >= 2 && !parse_u64_arg(argv[1], base_p)) ||
        (argc >= 3 && !parse_u64_arg(argv[2], base_g)) ||
        (argc >= 4 && !parse_u64_arg(argv[3], base_w)) ||
        (argc >= 5 && !parse_u64_arg(argv[4], base_x)) ||
        (argc >= 6 && !parse_pos_int_arg(argv[5], duration))) {
        std::cerr << "Использование: test2.exe [p] [g] [w] [x] [duration_sec > 0] [num_threads > 0]\n";
        return 1;
    }

    if (argc >= 7) {
        int custom_threads = 0;
        if (!parse_pos_int_arg(argv[6], custom_threads)) {
            std::cerr << "Ошибка: некорректное число потоков.\n";
            return 1;
        }
        max_threads = static_cast<unsigned int>(custom_threads);
    }

    auto factory_v1 = [=](unsigned int t) {
        uint64_t p = base_p ^ (t * 0x9E3779B97F4A7C15ULL);
        uint64_t g = base_g ^ (t * 0xBF58476D1CE4E5B9ULL);
        p ^= base_x; g ^= base_w; p ^= g;

        return [p, g]() mutable noexcept -> uint64_t {
            return cldiff_fast(&p, &g);
            };
        };

    auto factory_v2 = [=](unsigned int t) {
        uint64_t p = base_p ^ (t * 0x9E3779B97F4A7C15ULL);
        uint64_t g = base_g ^ (t * 0xBF58476D1CE4E5B9ULL);
        uint64_t w = base_w ^ (t * 0x94D049BB133111EBULL);
        uint64_t x = base_x ^ (t * 0xD6E8FEB86659FD93ULL);
        p ^= x; g ^= w; p ^= g; x ^= w;
        return V2Generator(p, g, w, x);
        };

    auto factory_v3 = [=](unsigned int t) {
        uint64_t p = base_p ^ (t * 0x9E3779B97F4A7C15ULL);
        uint64_t g = base_g ^ (t * 0xBF58476D1CE4E5B9ULL);
        uint64_t w = base_w ^ (t * 0x94D049BB133111EBULL);
        uint64_t x = base_x ^ (t * 0xD6E8FEB86659FD93ULL);
        p ^= x; g ^= w; p ^= g; x ^= w;

        return [p, g, w, x]() mutable noexcept -> uint64_t {
            return cldiffv3_fast(&p, &g, &w, &x);
            };
        };

    configure_process();

    std::cout << "Запуск комплексного бенчмарка CLDiff (Output-Equivalent Throughput)\n";
    std::cout << "Доступно логических ядер процессу: " << max_threads << " | Длительность этапа: " << duration << " сек.\n";

    run_benchmark("CLDiff v1 (Single-Thread)", factory_v1, 1, duration, avail_cpus);
    run_benchmark<CLDIFF_H_V2_BLOCK_SIZE>("CLDiff v2 (Single-Thread)", factory_v2, 1, duration, avail_cpus);
    run_benchmark("CLDiff v3 (Single-Thread)", factory_v3, 1, duration, avail_cpus);
    run_benchmark("CLDiff v1 (Multi-Thread)", factory_v1, max_threads, duration, avail_cpus);
    run_benchmark<CLDIFF_H_V2_BLOCK_SIZE>("CLDiff v2 (Multi-Thread)", factory_v2, max_threads, duration, avail_cpus);
    run_benchmark("CLDiff v3 (Multi-Thread)", factory_v3, max_threads, duration, avail_cpus);

    return 0;
}