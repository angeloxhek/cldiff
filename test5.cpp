// test5.cpp — Продвинутый криптоаналитический и структурный пакет тестирования CLDiff (v1, v2, v3)
// Включает:
//   0. Самопроверку математики (2-адический подъём Гензеля для T-функции, FWHT, биномиальное распределение и хи-квадрат).
//   1. Строгий условный BIC (Bit Independence Criterion) для фиксированных граничных входных бит (LSB/MID/MSB).
//   2. Многобитный и переносный дифференциальный анализ с проверкой биномиального распределения весов Хэмминга.
//   3. Точный спектр Уолша-Адамара (Exhaustive FWHT на редуцированной 8-битной модели 2^16) и 64-битный линейный анализ Мацуи по каждому слову.
//   4. Точный комбинаторный анализ прообразов 1- и 2-шагового выхода на редуцированной модели 2^16 (uint8_t).
//   5. Проверка восстановления состояния на 8-битных срезах (2^16 для v1/v2, 2^24 для v3) по перехвату 5 байт (40 бит).
//   6. Анализ обратимости полного состояния (Full-State Inversion Analysis): обратимость p_1 -> p_0 в v1,
//      небиективность шага g_0 -> g_1 при известном p_1 (36.8% Garden-of-Eden и коллизии) и разрушение T-функции в v2/v3.

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <iostream>
#include <iomanip>
#include <cstdint>
#include <vector>
#include <array>
#include <string>
#include <cmath>
#include <bit>
#include <algorithm>
#include <numeric>
#include <functional>
#include <chrono>
#include <thread>

#include "cldiff.h"

// ============================================================================
// 0. МАТЕМАТИЧЕСКОЕ ЯДРО, RAII-ПОТОКИ И САМОПРОВЕРКА
// ============================================================================

struct ThreadGroup {
    std::vector<std::thread> threads;
    explicit ThreadGroup(size_t n = 0) { threads.reserve(n); }
    ~ThreadGroup() noexcept { join_all(); }
    ThreadGroup(const ThreadGroup&) = delete;
    ThreadGroup& operator=(const ThreadGroup&) = delete;

    template <typename Fn>
    void emplace(Fn&& fn) { threads.emplace_back(std::forward<Fn>(fn)); }

    void join_all() noexcept {
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

static inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Регуляризованная верхняя неполная гамма-функция Q(a, x) для p-value распределения хи-квадрат
static double gamma_q(double a, double x) noexcept {
    if (x <= 0.0) return 1.0;
    if (a <= 0.0) return 0.0;

    constexpr double EPS = 1e-14;
    constexpr double FPMIN = 1e-300;
    const double gln = std::lgamma(a);

    if (x < a + 1.0) {
        double ap = a;
        double del = 1.0 / a;
        double sum = del;
        for (int n = 1; n <= 2000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::abs(del) < std::abs(sum) * EPS) break;
        }
        double p = sum * std::exp(-x + a * std::log(x) - gln);
        return std::clamp(1.0 - p, 0.0, 1.0);
    }
    else {
        double b = x + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 2000; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::abs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (std::abs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::abs(del - 1.0) <= EPS) break;
        }
        double q = std::exp(-x + a * std::log(x) - gln) * h;
        return std::clamp(q, 0.0, 1.0);
    }
}

static inline double chi2_p_value(double chi2, int dof) noexcept {
    if (dof <= 0) return 0.0;
    return gamma_q(0.5 * static_cast<double>(dof), 0.5 * chi2);
}

static inline double normal_two_tailed_p(double abs_z) noexcept {
    return std::erfc(abs_z / 1.4142135623730950488);
}

// Точное распределение Binomial(64, 0.5)
static const std::array<double, 65>& binomial64_probs() noexcept {
    static const std::array<double, 65> probs = []() {
        std::array<double, 65> p{};
        long double c = 1.0L;
        const long double scale = std::ldexp(1.0L, -64);
        for (int k = 0; k <= 64; ++k) {
            p[k] = static_cast<double>(c * scale);
            c = c * static_cast<long double>(64 - k) / static_cast<long double>(k + 1);
        }
        return p;
        }();
    return probs;
}

// Однопроходное вычисление хи-квадрат Пирсона по гистограмме весов Хэмминга [0..64] с объединением хвостов при E_k >= 20
static void compute_hw_chi2(const std::array<uint64_t, 65>& counts, uint64_t total_samples, double& out_chi2, int& out_dof) noexcept {
    const auto& probs = binomial64_probs();
    constexpr double MIN_EXP = 20.0;
    double chi2 = 0.0;
    double obs_pool = 0.0, exp_pool = 0.0;
    double last_obs = 0.0, last_exp = 0.0;
    int bins = 0;

    for (int k = 0; k <= 64; ++k) {
        obs_pool += static_cast<double>(counts[k]);
        exp_pool += probs[k] * static_cast<double>(total_samples);
        if (exp_pool >= MIN_EXP) {
            if (bins > 0) {
                double d = last_obs - last_exp;
                chi2 += (d * d) / last_exp;
            }
            last_obs = obs_pool;
            last_exp = exp_pool;
            obs_pool = 0.0;
            exp_pool = 0.0;
            ++bins;
        }
    }
    if (bins > 0) {
        last_obs += obs_pool;
        last_exp += exp_pool;
        double d = last_obs - last_exp;
        chi2 += (d * d) / last_exp;
    }
    out_chi2 = chi2;
    out_dof = std::max(1, bins - 1);
}

// Побитовый 2-адический подъём Гензеля для обращения T-функции y = x + (x^2 | C) mod 2^64
static inline uint64_t invert_tfunc64(uint64_t y, uint64_t c) noexcept {
    uint64_t x = 0;
    for (int i = 0; i < 64; ++i) {
        uint64_t f_low = x + ((x * x) | c);
        uint64_t diff_bit = (y ^ f_low) & (1ULL << i);
        x |= diff_bit;
    }
    return x;
}

// Быстрое преобразование Уолша-Адамара (in-place FWHT)
static void fwht(std::vector<int32_t>& a) noexcept {
    const size_t n = a.size();
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                int32_t u = a[i + j];
                int32_t v = a[i + len + j];
                a[i + j] = u + v;
                a[i + len + j] = u - v;
            }
        }
    }
}

static bool selftest_math() noexcept {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < 10000; ++i) {
        uint64_t x = splitmix64(rng);
        uint64_t c = 5ULL;
        uint64_t y = x + ((x * x) | c);
        if (invert_tfunc64(y, c) != x) return false;
    }

    std::vector<int32_t> spec(256, 0);
    const uint8_t secret_mask = 0x5AU;
    for (int x = 0; x < 256; ++x) {
        int bit = std::popcount(static_cast<unsigned>(x & secret_mask)) & 1;
        spec[x] = bit ? -1 : 1;
    }
    fwht(spec);
    if (spec[secret_mask] != 256) return false;
    for (int m = 0; m < 256; ++m) {
        if (m != secret_mask && spec[m] != 0) return false;
    }

    const auto& probs = binomial64_probs();
    double sum_p = 0.0;
    for (double p : probs) sum_p += p;
    if (std::abs(sum_p - 1.0) > 1e-14) return false;

    return true;
}

// ============================================================================
// 1. СТРОГИЙ УСЛОВНЫЙ BIC (Bit Independence Criterion)
// ============================================================================

struct BicSubtestSpec {
    const char* label;
    int gen_id;      // 1=v1, 2=v2, 3=v3
    int word_idx;    // 0=p, 1=g, 2=w, 3=x
    int bit_idx;     // 0 (LSB), 31 (MID), 63 (MSB)
    size_t v2_coord; // индекс внутри блока v2 (0 или 511)
};

static bool test_strict_bic(uint64_t samples_per_bit) {
    constexpr size_t NUM_BIT_PAIRS = (64 * 63) / 2; // 2016 пар выходных бит
    constexpr double ALPHA_FAIL = 1e-4;

    std::cout << "=== 1. Критерий независимости бит (Strict Per-Input-Bit BIC, N=" << samples_per_bit << "/бит) ===\n";

    const std::vector<BicSubtestSpec> specs = {
        {"v1 | p[0] (LSB)",       1, 0,  0, 0},
        {"v1 | p[63] (MSB)",      1, 0, 63, 0},
        {"v1 | g[0] (LSB)",       1, 1,  0, 0},
        {"v1 | g[63] (MSB)",      1, 1, 63, 0},
        {"v2[0] | p[0] (LSB)",    2, 0,  0, 0},
        {"v2[0] | g[63] (MSB)",   2, 1, 63, 0},
        {"v2[511] | w[31] (MID)", 2, 2, 31, 511},
        {"v2[511] | x[63] (MSB)", 2, 3, 63, 511},
        {"v3 | p[0] (LSB)",       3, 0,  0, 0},
        {"v3 | g[63] (MSB)",      3, 1, 63, 0},
        {"v3 | w[31] (MID)",      3, 2, 31, 0},
        {"v3 | x[63] (MSB)",      3, 3, 63, 0},
    };

    const double total_chi2_hypotheses = static_cast<double>(specs.size());
    const double total_pair_hypotheses = static_cast<double>(specs.size() * NUM_BIT_PAIRS);
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(samples_per_bit));
    bool all_ok = true;

    unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());

    for (const auto& sp : specs) {
        auto t0 = std::chrono::steady_clock::now();

        std::vector<std::array<uint64_t, NUM_BIT_PAIRS>> thread_counts(num_threads);
        for (auto& tc : thread_counts) tc.fill(0);

        {
            ThreadGroup workers(num_threads);
            for (unsigned tid = 0; tid < num_threads; ++tid) {
                uint64_t start = (samples_per_bit * tid) / num_threads;
                uint64_t end = (samples_per_bit * (tid + 1)) / num_threads;
                workers.emplace([&, tid, start, end]() {
                    auto& local = thread_counts[tid];
                    uint64_t rng = 0x7152639485A6B7C8ULL ^ (static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL)
                        ^ (static_cast<uint64_t>(sp.gen_id * 100 + sp.word_idx * 10 + sp.bit_idx) << 16);
                    const uint64_t flip_mask = (1ULL << sp.bit_idx);

                    alignas(64) uint64_t blk1[CLDIFF_H_V2_BLOCK_SIZE];
                    alignas(64) uint64_t blk2[CLDIFF_H_V2_BLOCK_SIZE];

                    for (uint64_t s = start; s < end; ++s) {
                        uint64_t w1[4] = { splitmix64(rng), splitmix64(rng), splitmix64(rng), splitmix64(rng) };
                        uint64_t w2[4] = { w1[0], w1[1], w1[2], w1[3] };
                        w2[sp.word_idx] ^= flip_mask;

                        uint64_t diff = 0;
                        if (sp.gen_id == 1) {
                            diff = cldiff_fast(&w1[0], &w1[1]) ^ cldiff_fast(&w2[0], &w2[1]);
                        }
                        else if (sp.gen_id == 2) {
                            cldiffv2_fast(&w1[0], &w1[1], &w1[2], &w1[3], blk1);
                            cldiffv2_fast(&w2[0], &w2[1], &w2[2], &w2[3], blk2);
                            diff = blk1[sp.v2_coord] ^ blk2[sp.v2_coord];
                        }
                        else {
                            diff = cldiffv3_fast(&w1[0], &w1[1], &w1[2], &w1[3]) ^ cldiffv3_fast(&w2[0], &w2[1], &w2[2], &w2[3]);
                        }

                        size_t pair_idx = 0;
                        for (int i = 0; i < 64; ++i) {
                            uint64_t bi = (diff >> i) & 1ULL;
                            for (int j = i + 1; j < 64; ++j) {
                                uint64_t bj = (diff >> j) & 1ULL;
                                local[pair_idx++] += (bi ^ bj);
                            }
                        }
                    }
                    });
            }
        }

        std::array<uint64_t, NUM_BIT_PAIRS> total_counts{};
        for (unsigned tid = 0; tid < num_threads; ++tid) {
            for (size_t k = 0; k < NUM_BIT_PAIRS; ++k) {
                total_counts[k] += thread_counts[tid][k];
            }
        }

        const double expected = 0.5 * static_cast<double>(samples_per_bit);
        const double var = 0.25 * static_cast<double>(samples_per_bit);
        double chi2 = 0.0;
        double max_bias = 0.0;
        double max_z = 0.0;

        for (size_t k = 0; k < NUM_BIT_PAIRS; ++k) {
            double obs = static_cast<double>(total_counts[k]);
            double d = obs - expected;
            chi2 += (d * d) / var;
            double bias = std::abs(obs / static_cast<double>(samples_per_bit) - 0.5);
            if (bias > max_bias) {
                max_bias = bias;
                max_z = 2.0 * bias / inv_sqrt_n;
            }
        }

        double p_chi2_bonf = std::min(1.0, chi2_p_value(chi2, static_cast<int>(NUM_BIT_PAIRS)) * total_chi2_hypotheses);
        double p_z_bonf = std::min(1.0, normal_two_tailed_p(max_z) * total_pair_hypotheses);
        bool ok = (p_z_bonf >= ALPHA_FAIL) && (p_chi2_bonf >= ALPHA_FAIL);
        if (!ok) all_ok = false;

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  [" << std::left << std::setw(21) << sp.label << std::right << "] "
            << "max_bias=" << std::fixed << std::setprecision(5) << max_bias
            << " (|Z|=" << std::setprecision(2) << max_z
            << ", p_z=" << std::scientific << std::setprecision(2) << p_z_bonf << ") | "
            << "chi2=" << std::fixed << std::setprecision(1) << std::setw(6) << chi2 << "/2016 "
            << (ok ? "[OK]" : "[FAIL]")
            << std::setprecision(1) << " [" << dt << "s]\n";
    }
    return all_ok;
}

// ============================================================================
// 2. МНОГОБИТНЫЙ И ПЕРЕНОСНЫЙ ДИФФЕРЕНЦИАЛЬНЫЙ АНАЛИЗ (С ХИ-КВАДРАТ ВЕСОВ ХЭММИНГА)
// ============================================================================

struct DiffMaskSpec {
    const char* name;
    uint64_t mask;
};

static bool test_multibit_differentials(uint64_t trials) {
    std::cout << "\n=== 2. Многобитный и переносный дифференциальный криптоанализ (N=" << trials << "/маска) ===\n";

    const std::vector<DiffMaskSpec> masks = {
        {"Adjacent LSBs (0x03)",      0x0000000000000003ULL},
        {"MSB + LSB (0x8000..01)",    0x8000000000000001ULL},
        {"Top 2 MSBs (0xC000..00)",   0xC000000000000000ULL},
        {"Alternating (0x5555..55)",  0x5555555555555555ULL}
    };

    const double total_hypotheses = static_cast<double>(masks.size() * 3);
    unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());
    bool all_ok = true;

    for (const auto& m : masks) {
        std::array<std::array<uint64_t, 65>, 3> hw_hist{};
        std::array<uint64_t, 3> zero_collisions{ 0, 0, 0 };

        std::vector<std::array<std::array<uint64_t, 65>, 3>> thread_hist(num_threads);
        std::vector<std::array<uint64_t, 3>> thread_cols(num_threads, { 0, 0, 0 });

        {
            ThreadGroup workers(num_threads);
            for (unsigned tid = 0; tid < num_threads; ++tid) {
                uint64_t start = (trials * tid) / num_threads;
                uint64_t end = (trials * (tid + 1)) / num_threads;
                workers.emplace([&, tid, start, end]() {
                    uint64_t rng = 0xABCDEF0123456789ULL ^ (static_cast<uint64_t>(tid + 1) * 0xBF58476D1CE4E5B9ULL) ^ m.mask;
                    alignas(64) uint64_t b1[CLDIFF_H_V2_BLOCK_SIZE];
                    alignas(64) uint64_t b2[CLDIFF_H_V2_BLOCK_SIZE];

                    for (uint64_t t = start; t < end; ++t) {
                        uint64_t p = splitmix64(rng), g = splitmix64(rng), w = splitmix64(rng), x = splitmix64(rng);

                        {
                            uint64_t p1 = p, g1 = g;
                            uint64_t p2 = p ^ m.mask, g2 = g ^ m.mask;
                            uint64_t d = cldiff_fast(&p1, &g1) ^ cldiff_fast(&p2, &g2);
                            if (d == 0) ++thread_cols[tid][0];
                            ++thread_hist[tid][0][std::popcount(d)];
                        }
                        {
                            uint64_t p1 = p, g1 = g, w1 = w, x1 = x;
                            uint64_t p2 = p ^ m.mask, g2 = g ^ m.mask, w2 = w ^ m.mask, x2 = x ^ m.mask;
                            cldiffv2_fast(&p1, &g1, &w1, &x1, b1);
                            cldiffv2_fast(&p2, &g2, &w2, &x2, b2);
                            uint64_t d = b1[0] ^ b2[0];
                            if (d == 0) ++thread_cols[tid][1];
                            ++thread_hist[tid][1][std::popcount(d)];
                        }
                        {
                            uint64_t p1 = p, g1 = g, w1 = w, x1 = x;
                            uint64_t p2 = p ^ m.mask, g2 = g ^ m.mask, w2 = w ^ m.mask, x2 = x ^ m.mask;
                            uint64_t d = cldiffv3_fast(&p1, &g1, &w1, &x1) ^ cldiffv3_fast(&p2, &g2, &w2, &x2);
                            if (d == 0) ++thread_cols[tid][2];
                            ++thread_hist[tid][2][std::popcount(d)];
                        }
                    }
                    });
            }
        }

        for (unsigned tid = 0; tid < num_threads; ++tid) {
            for (int g = 0; g < 3; ++g) {
                zero_collisions[g] += thread_cols[tid][g];
                for (int k = 0; k <= 64; ++k) {
                    hw_hist[g][k] += thread_hist[tid][g][k];
                }
            }
        }

        std::cout << "  Маска [" << std::left << std::setw(24) << m.name << std::right << "]: ";
        const char* gnames[3] = { "v1", "v2", "v3" };
        bool mask_ok = true;
        for (int g = 0; g < 3; ++g) {
            double chi2 = 0.0;
            int dof = 1;
            compute_hw_chi2(hw_hist[g], trials, chi2, dof);
            double p_bonf = std::min(1.0, chi2_p_value(chi2, dof) * total_hypotheses);

            uint64_t total_bits = 0;
            for (int k = 0; k <= 64; ++k) total_bits += hw_hist[g][k] * static_cast<uint64_t>(k);
            double avg_hw = static_cast<double>(total_bits) / static_cast<double>(trials);

            bool ok = (zero_collisions[g] == 0) && (p_bonf >= 1e-4);
            if (!ok) { mask_ok = false; all_ok = false; }

            std::cout << gnames[g] << "(HW=" << std::fixed << std::setprecision(3) << avg_hw
                << ", col=" << zero_collisions[g]
                << ", p=" << std::scientific << std::setprecision(1) << p_bonf << ") ";
        }
        std::cout << (mask_ok ? "[OK]\n" : "[FAIL]\n");
    }
    return all_ok;
}

// ============================================================================
// 3. ТОЧНЫЙ СПЕКТР УОЛША-АДАМАРА (FWHT НА 8-БИТНОЙ МОДЕЛИ) И 64-БИТНЫЙ АНАЛИЗ МАЦУИ
// ============================================================================

static bool test_walsh_spectrum_and_linear(uint64_t linear64_samples) {
    std::cout << "\n=== 3. Спектр Уолша-Адамара (8-бит редукция, FWHT 2^16) и 64-битный линейный анализ Мацуи ===\n";
    bool all_ok = true;

    // 3A. Полный перебор всех 2^16 = 65 536 состояний (p, g) на редуцированной модели uint8_t
    // Отдельно измеряем:
    //   - Unconditional Bias (alpha = 0): дисбаланс самих выходных масок beta in 1..255
    //   - Linear Correlation (alpha != 0): корреляцию между входом и выходом по 16 646 144 нетривиальным парам (alpha, beta)
    constexpr size_t N16 = 65536;
    std::vector<uint8_t> truth_v1(N16), truth_v2(N16), truth_v3(N16);
    alignas(64) uint8_t blk8[CLDIFF_H_V2_BLOCK_SIZE];

    for (size_t s = 0; s < N16; ++s) {
        uint8_t p = static_cast<uint8_t>(s & 0xFFU);
        uint8_t g = static_cast<uint8_t>((s >> 8) & 0xFFU);

        {
            uint8_t p1 = p, g1 = g;
            truth_v1[s] = cldiff_fast(&p1, &g1);
        }
        {
            uint8_t p2 = p, g2 = g, w2 = 0xA5U, x2 = 0x3CU;
            cldiffv2_fast(&p2, &g2, &w2, &x2, blk8);
            truth_v2[s] = blk8[0];
        }
        {
            uint8_t p3 = p, g3 = g, w3 = 0xA5U, x3 = 0x3CU;
            truth_v3[s] = cldiffv3_fast(&p3, &g3, &w3, &x3);
        }
    }

    int32_t max_uncond_w[3] = { 0, 0, 0 };
    int32_t max_linear_w[3] = { 0, 0, 0 };
    const std::vector<uint8_t>* tables[3] = { &truth_v1, &truth_v2, &truth_v3 };

    std::vector<int32_t> vec(N16);
    for (int g = 0; g < 3; ++g) {
        const auto& tbl = *tables[g];
        for (int beta = 1; beta < 256; ++beta) {
            for (size_t s = 0; s < N16; ++s) {
                int parity = (std::popcount(static_cast<unsigned>(tbl[s] & beta)) & 1);
                vec[s] = parity ? -1 : 1;
            }
            fwht(vec);
            max_uncond_w[g] = std::max(max_uncond_w[g], std::abs(vec[0]));
            for (size_t alpha = 1; alpha < N16; ++alpha) {
                int32_t w = std::abs(vec[alpha]);
                if (w > max_linear_w[g]) max_linear_w[g] = w;
            }
        }
    }

    // Для случайного отображения 16->8 бит максимум |W| по 1.67e7 маскам составляет ~1500 (bias ~= 0.0114).
    // Калиброванный порог max_bias < 0.020 (|W| < 2621) гарантирует близость спектра к теоретическому пределу случайного оракула.
    constexpr double MAX_ALLOWED_WALSH_BIAS = 0.020;
    std::cout << "  [3A] Точный спектр Уолша-Адамара (8-бит редукция, 255x65535 = 16.7M аппроксимаций, порог bias < 0.020):\n";
    const char* gnames[3] = { "v1<uint8_t>", "v2<uint8_t>", "v3<uint8_t>" };
    for (int g = 0; g < 3; ++g) {
        double uncond_eps = static_cast<double>(max_uncond_w[g]) / (2.0 * static_cast<double>(N16));
        double linear_eps = static_cast<double>(max_linear_w[g]) / (2.0 * static_cast<double>(N16));
        double nonlinearity = 0.5 * static_cast<double>(N16 - max_linear_w[g]);
        bool ok = (linear_eps < MAX_ALLOWED_WALSH_BIAS) && (uncond_eps < MAX_ALLOWED_WALSH_BIAS);
        if (!ok) all_ok = false;
        std::cout << "       " << gnames[g]
            << ": uncond_bias(a=0)=" << std::fixed << std::setprecision(5) << uncond_eps
            << " | max_lin_bias(a!=0)=" << linear_eps << " (|W|=" << max_linear_w[g] << "/65536"
            << ", NL=" << std::setprecision(0) << nonlinearity << ") "
            << (ok ? "[OK]" : "[FAIL]") << "\n";
    }

    // 3B. 64-битный структурный линейный криптоанализ Мацуи:
    // 128 масок (64 однобитных 1ULL<<i, 63 смежных переносных 3ULL<<i, 1 циклическая MSB+LSB).
    // Проверяем как индивидуальные маски каждого слова состояния (p, g, w, x), так и общую маску (p^g^w^x).
    constexpr size_t NUM_MASKS = 128;
    std::array<uint64_t, NUM_MASKS> masks64{};
    for (size_t i = 0; i < 64; ++i) masks64[i] = (1ULL << i);
    for (size_t i = 0; i < 63; ++i) masks64[64 + i] = (3ULL << i);
    masks64[127] = 0x8000000000000001ULL;

    // 5 конфигураций входных масок: [0]=p, [1]=g, [2]=w, [3]=x, [4]=p^g^w^x (для v1 активны p, g, p^g)
    constexpr size_t NUM_IN_MODES = 5;
    constexpr size_t PAIRS_PER_MODE = NUM_MASKS * NUM_MASKS; // 16 384
    constexpr size_t TOTAL_CELLS = NUM_IN_MODES * PAIRS_PER_MODE;

    const double total_hyp = static_cast<double>((3 + 5 + 5) * PAIRS_PER_MODE);
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(linear64_samples));

    unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::array<std::vector<uint32_t>, 3>> thread_matches(num_threads);
    for (unsigned tid = 0; tid < num_threads; ++tid) {
        for (int g = 0; g < 3; ++g) {
            thread_matches[tid][g].assign(TOTAL_CELLS, 0);
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    {
        ThreadGroup workers(num_threads);
        for (unsigned tid = 0; tid < num_threads; ++tid) {
            uint64_t start = (linear64_samples * tid) / num_threads;
            uint64_t end = (linear64_samples * (tid + 1)) / num_threads;
            workers.emplace([&, tid, start, end]() {
                uint64_t rng = 0x13579BDF2468ACE0ULL ^ (static_cast<uint64_t>(tid + 1) * 0x94D049BB133111EBULL);
                alignas(64) uint64_t blk[CLDIFF_H_V2_BLOCK_SIZE];

                auto& m_v1 = thread_matches[tid][0];
                auto& m_v2 = thread_matches[tid][1];
                auto& m_v3 = thread_matches[tid][2];

                std::array<std::array<uint8_t, NUM_MASKS>, NUM_IN_MODES> in_par{};
                std::array<uint8_t, NUM_MASKS> in_par_v1_xor{};
                std::array<uint8_t, NUM_MASKS> out_par1{}, out_par2{}, out_par3{};

                for (uint64_t s = start; s < end; ++s) {
                    uint64_t p = splitmix64(rng), g = splitmix64(rng), w = splitmix64(rng), x = splitmix64(rng);
                    uint64_t words[NUM_IN_MODES] = { p, g, w, x, p ^ g ^ w ^ x };
                    uint64_t state_v1_xor = p ^ g;

                    uint64_t p1 = p, g1 = g;
                    uint64_t o1 = cldiff_fast(&p1, &g1);

                    uint64_t p2 = p, g2 = g, w2 = w, x2 = x;
                    cldiffv2_fast(&p2, &g2, &w2, &x2, blk);
                    uint64_t o2 = blk[0];

                    uint64_t p3 = p, g3 = g, w3 = w, x3 = x;
                    uint64_t o3 = cldiffv3_fast(&p3, &g3, &w3, &x3);

                    // Предвычисляем чётности входов и выходов один раз на сэмпл (ускорение в 128 раз)
                    for (size_t j = 0; j < NUM_MASKS; ++j) {
                        uint64_t mask = masks64[j];
                        for (size_t mode = 0; mode < NUM_IN_MODES; ++mode) {
                            in_par[mode][j] = static_cast<uint8_t>(std::popcount(words[mode] & mask) & 1);
                        }
                        in_par_v1_xor[j] = static_cast<uint8_t>(std::popcount(state_v1_xor & mask) & 1);
                        out_par1[j] = static_cast<uint8_t>(std::popcount(o1 & mask) & 1);
                        out_par2[j] = static_cast<uint8_t>(std::popcount(o2 & mask) & 1);
                        out_par3[j] = static_cast<uint8_t>(std::popcount(o3 & mask) & 1);
                    }

                    for (size_t mode = 0; mode < NUM_IN_MODES; ++mode) {
                        const size_t mode_offset = mode * PAIRS_PER_MODE;
                        for (size_t i = 0; i < NUM_MASKS; ++i) {
                            const size_t row = mode_offset + i * NUM_MASKS;
                            const uint8_t ip23 = in_par[mode][i];
                            const uint8_t ip1 = (mode == 4) ? in_par_v1_xor[i] : in_par[mode][i];

                            if (mode <= 1 || mode == 4) {
                                for (size_t j = 0; j < NUM_MASKS; ++j) {
                                    m_v1[row + j] += (ip1 == out_par1[j]);
                                }
                            }
                            for (size_t j = 0; j < NUM_MASKS; ++j) {
                                m_v2[row + j] += (ip23 == out_par2[j]);
                                m_v3[row + j] += (ip23 == out_par3[j]);
                            }
                        }
                    }
                }
                });
        }
    }

    double max_bias64[3] = { 0.0, 0.0, 0.0 };
    double max_z64[3] = { 0.0, 0.0, 0.0 };
    for (int g = 0; g < 3; ++g) {
        for (size_t mode = 0; mode < NUM_IN_MODES; ++mode) {
            if (g == 0 && (mode == 2 || mode == 3)) continue; // у v1 нет слов w и x
            const size_t mode_offset = mode * PAIRS_PER_MODE;
            for (size_t idx = 0; idx < PAIRS_PER_MODE; ++idx) {
                uint64_t cnt = 0;
                for (unsigned tid = 0; tid < num_threads; ++tid) {
                    cnt += thread_matches[tid][g][mode_offset + idx];
                }
                double bias = std::abs(static_cast<double>(cnt) / static_cast<double>(linear64_samples) - 0.5);
                if (bias > max_bias64[g]) {
                    max_bias64[g] = bias;
                    max_z64[g] = 2.0 * bias / inv_sqrt_n;
                }
            }
        }
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  [3B] 64-битные индивидуальные (p,g,w,x) и комбинированные маски ("
        << (NUM_IN_MODES * PAIRS_PER_MODE) << " аппроксимаций, N=" << linear64_samples << "):\n       ";
    const char* gnames64[3] = { "v1", "v2", "v3" };
    bool lin64_ok = true;
    for (int g = 0; g < 3; ++g) {
        double p_bonf = std::min(1.0, normal_two_tailed_p(max_z64[g]) * total_hyp);
        if (p_bonf < 1e-4) { lin64_ok = false; all_ok = false; }
        std::cout << gnames64[g] << ": max_bias=" << std::fixed << std::setprecision(5) << max_bias64[g]
            << " (|Z|=" << std::setprecision(2) << max_z64[g]
            << ", p_bonf=" << std::scientific << std::setprecision(2) << p_bonf << ") ";
    }
    std::cout << (lin64_ok ? "[OK]" : "[FAIL]") << std::fixed << std::setprecision(1) << " [" << dt << "s]\n";
    return all_ok;
}

// ============================================================================
// 4. АНАЛИЗ ПРООБРАЗОВ 1- И 2-ШАГОВОГО ВЫХОДА НА 8-БИТНОЙ МОДЕЛИ (2^16 СОСТОЯНИЙ)
// ============================================================================

static bool test_exact_preimage_structure() {
    std::cout << "\n=== 4. Анализ прообразов выхода на редуцированной 8-битной модели (2^16 = 65 536 состояний) ===\n";
    bool all_ok = true;

    constexpr size_t N16 = 65536;
    std::array<std::array<uint32_t, 256>, 3> freq_1step{};
    std::vector<uint16_t> freq_2step_v1(N16, 0), freq_2step_v2(N16, 0), freq_2step_v3(N16, 0);
    alignas(64) uint8_t blk[CLDIFF_H_V2_BLOCK_SIZE];

    for (size_t s = 0; s < N16; ++s) {
        uint8_t p = static_cast<uint8_t>(s & 0xFFU);
        uint8_t g = static_cast<uint8_t>((s >> 8) & 0xFFU);

        {
            uint8_t p1 = p, g1 = g;
            uint8_t o0 = cldiff_fast(&p1, &g1);
            uint8_t o1 = cldiff_fast(&p1, &g1);
            ++freq_1step[0][o0];
            ++freq_2step_v1[(static_cast<size_t>(o0) << 8) | o1];
        }
        {
            uint8_t p2 = p, g2 = g, w2 = 0x5AU, x2 = 0xC3U;
            cldiffv2_fast(&p2, &g2, &w2, &x2, blk);
            uint8_t o0 = blk[0];
            uint8_t o1 = blk[1];
            ++freq_1step[1][o0];
            ++freq_2step_v2[(static_cast<size_t>(o0) << 8) | o1];
        }
        {
            uint8_t p3 = p, g3 = g, w3 = 0x5AU, x3 = 0xC3U;
            uint8_t o0 = cldiffv3_fast(&p3, &g3, &w3, &x3);
            uint8_t o1 = cldiffv3_fast(&p3, &g3, &w3, &x3);
            ++freq_1step[2][o0];
            ++freq_2step_v3[(static_cast<size_t>(o0) << 8) | o1];
        }
    }

    uint32_t min_1 = 65536U, max_1 = 0U;
    double chi2_1step = 0.0;
    for (int b = 0; b < 256; ++b) {
        uint32_t c = freq_1step[0][b];
        if (c < min_1) min_1 = c;
        if (c > max_1) max_1 = c;
        double d = static_cast<double>(c) - 256.0;
        chi2_1step += (d * d) / 256.0;
    }
    double p_1step = chi2_p_value(chi2_1step, 255);
    bool v1_1step_ok = (p_1step >= 1e-4);
    if (!v1_1step_ok) all_ok = false;
    std::cout << "  [4A] 1-шаговая равномерность v1<uint8_t> (2^16 -> 2^8): min=" << min_1
        << ", max=" << max_1 << " (ожид. 256 +- 16.0), chi2=" << std::fixed << std::setprecision(1)
        << chi2_1step << "/255, p=" << std::setprecision(4) << p_1step
        << (v1_1step_ok ? " [OK]\n" : " [FAIL]\n");

    const std::vector<uint16_t>* f2[3] = { &freq_2step_v1, &freq_2step_v2, &freq_2step_v3 };
    const char* names[3] = { "v1<uint8_t>", "v2<uint8_t>", "v3<uint8_t>" };

    // Для случайного отображения F: 2^16 -> 2^16 пуассоновская доля пустых образов равна e^-1 ~= 36.79% (34%..40%)
    std::cout << "  [4B] 2-шаговое отображение среза (p, g) -> (out0, out1) (эталон случайного отображения e^-1 ~= 36.79%):\n";
    for (int g = 0; g < 3; ++g) {
        size_t zero_pre = 0, one_pre = 0, multi_pre = 0;
        uint16_t max_pre = 0;
        for (size_t i = 0; i < N16; ++i) {
            uint16_t c = (*f2[g])[i];
            if (c == 0) ++zero_pre;
            else if (c == 1) ++one_pre;
            else ++multi_pre;
            if (c > max_pre) max_pre = c;
        }
        double zero_pct = 100.0 * static_cast<double>(zero_pre) / static_cast<double>(N16);
        double one_pct = 100.0 * static_cast<double>(one_pre) / static_cast<double>(N16);
        bool ok = (zero_pct > 34.0 && zero_pct < 40.0);
        if (!ok) all_ok = false;

        std::cout << "       " << names[g]
            << ": 0 прообразов=" << std::fixed << std::setprecision(2) << zero_pct << "% (" << zero_pre << ")"
            << " | 1 прообраз=" << one_pct << "%"
            << " | >=2 склеек=" << multi_pre << " (max=" << max_pre << ") "
            << (ok ? "[OK]" : "[FAIL]") << "\n";
    }
    return all_ok;
}

// ============================================================================
// 5. ПРОВЕРКА ОДНОЗНАЧНОСТИ ОПРЕДЕЛЕНИЯ СОСТОЯНИЯ НА 8-БИТНЫХ СРЕЗАХ
// ============================================================================

static bool test_state_recovery_slices() {
    std::cout << "\n=== 5. Однозначность определения состояния по 5 байтам выхода (8-битная редукция, срезы 2^16 и 2^24) ===\n";
    bool all_ok = true;

    uint8_t sec_p = 0xD4U, sec_g = 0x7BU, sec_w = 0x9CU, sec_x = 0x3EU;
    uint8_t target_v1[5]{};
    {
        uint8_t p = sec_p, g = sec_g;
        for (int i = 0; i < 5; ++i) target_v1[i] = cldiff_fast(&p, &g);
    }

    uint32_t cand_v1_1byte = 0;
    uint32_t cand_v1_5byte = 0;
    for (uint32_t s = 0; s < 65536U; ++s) {
        uint8_t p = static_cast<uint8_t>(s & 0xFFU);
        uint8_t g = static_cast<uint8_t>((s >> 8) & 0xFFU);
        // cldiff_fast модифицирует (p, g) на каждом шаге, порождая последовательные байты потока
        if (cldiff_fast(&p, &g) != target_v1[0]) continue;
        ++cand_v1_1byte;
        bool match_all = true;
        for (int i = 1; i < 5; ++i) {
            if (cldiff_fast(&p, &g) != target_v1[i]) { match_all = false; break; }
        }
        if (match_all) ++cand_v1_5byte;
    }

    // Срез 2^16 (p, g) для v2<uint8_t> при фиксированных (w, x) и срез 2^24 (p, g, w) для v3<uint8_t> при фиксированном x
    uint8_t target_v2[5]{}, target_v3[5]{};
    alignas(64) uint8_t blk[CLDIFF_H_V2_BLOCK_SIZE];
    {
        uint8_t p = sec_p, g = sec_g, w = sec_w, x = sec_x;
        cldiffv2_fast(&p, &g, &w, &x, blk);
        for (int i = 0; i < 5; ++i) target_v2[i] = blk[i];
    }
    {
        uint8_t p = sec_p, g = sec_g, w = sec_w, x = sec_x;
        for (int i = 0; i < 5; ++i) target_v3[i] = cldiffv3_fast(&p, &g, &w, &x);
    }

    uint64_t cand_v2_5byte = 0;
    uint64_t cand_v3_5byte = 0;
    unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<uint64_t> thr_v2(num_threads, 0), thr_v3(num_threads, 0);

    constexpr uint64_t TOTAL_24BIT = (1ULL << 24);
    {
        ThreadGroup workers(num_threads);
        for (unsigned tid = 0; tid < num_threads; ++tid) {
            uint64_t start = (TOTAL_24BIT * static_cast<uint64_t>(tid)) / num_threads;
            uint64_t end = (TOTAL_24BIT * static_cast<uint64_t>(tid + 1)) / num_threads;
            workers.emplace([&, tid, start, end]() {
                alignas(64) uint8_t local_blk[CLDIFF_H_V2_BLOCK_SIZE];
                for (uint64_t s = start; s < end; ++s) {
                    uint8_t p0 = static_cast<uint8_t>(s & 0xFFU);
                    uint8_t g0 = static_cast<uint8_t>((s >> 8) & 0xFFU);
                    uint8_t w0 = static_cast<uint8_t>((s >> 16) & 0xFFU);

                    {
                        uint8_t p = p0, g = g0, w = w0, x = sec_x;
                        if (cldiffv3_fast(&p, &g, &w, &x) == target_v3[0] &&
                            cldiffv3_fast(&p, &g, &w, &x) == target_v3[1] &&
                            cldiffv3_fast(&p, &g, &w, &x) == target_v3[2] &&
                            cldiffv3_fast(&p, &g, &w, &x) == target_v3[3] &&
                            cldiffv3_fast(&p, &g, &w, &x) == target_v3[4]) {
                            ++thr_v3[tid];
                        }
                    }
                    if (w0 == sec_w) {
                        uint8_t p = p0, g = g0, w = w0, x = sec_x;
                        cldiffv2_fast(&p, &g, &w, &x, local_blk);
                        if (local_blk[0] == target_v2[0] && local_blk[1] == target_v2[1] &&
                            local_blk[2] == target_v2[2] && local_blk[3] == target_v2[3] &&
                            local_blk[4] == target_v2[4]) {
                            ++thr_v2[tid];
                        }
                    }
                }
                });
        }
    }

    for (unsigned tid = 0; tid < num_threads; ++tid) {
        cand_v2_5byte += thr_v2[tid];
        cand_v3_5byte += thr_v3[tid];
    }

    bool ok = (cand_v1_1byte >= 192U && cand_v1_1byte <= 320U) && (cand_v1_5byte == 1U) && (cand_v2_5byte == 1ULL) && (cand_v3_5byte == 1ULL);
    if (!ok) all_ok = false;
    std::cout << "  [v1<uint8_t> | полное 2^16] после 1 байта: " << cand_v1_1byte << " канд. (ожид. 256 +- 16.0) | после 5 байт: " << cand_v1_5byte << " канд.\n";
    std::cout << "  [v2<uint8_t> | срез 2^16 (p,g)] после 5 байт: " << cand_v2_5byte << " канд. из 65 536\n";
    std::cout << "  [v3<uint8_t> | срез 2^24 (p,g,w)] после 5 байт: " << cand_v3_5byte << " канд. из 16 777 216\n";
    std::cout << "  Вердикт однозначности на исследуемых срезах: " << (ok ? "[OK]" : "[FAIL]") << "\n";
    return all_ok;
}

// ============================================================================
// 6. АНАЛИЗ ОБРАТИМОСТИ ПОЛНОГО СОСТОЯНИЯ (FULL-STATE INVERSION & COLLISION ANALYSIS)
// ============================================================================
// Математически строгая проверка в модели полной компрометации пост-состояния S_1:
//   6A. В v1 переход p_1 = p_0 + (p_0^2 | 5) автономен и обратим по Гензелю (100% восстановление p_0 из p_1).
//       Однако переход g_0 -> g_1 даже при ПОЛНОСТЬЮ ИЗВЕСТНОМ p_1 включает правые сдвиги g += (g >> s1) ^ (g >> s2),
//       разрушающие биективность T-функции! На полном переборе всех 2^16 = 65 536 значений g_0 в v1<uint16_t>
//       доказываем, что при известном (p_1, g_1):
//         - ~36.8% состояний g_1 вообще не имеют прообразов (Garden-of-Eden);
//         - ~63.2% реальных переходов (p_0, g_0) -> (p_1, g_1) имеют >= 2 коллизирующих пред-состояний g_0' != g_0!
//   6B. В v2 и v3 за счёт перекрёстной инъекции (p ^= x, w ^= g) даже знание ПОЛНОГО пост-состояния (p_1, g_1, w_1, x_1)
//       и снятие финального XOR перед подъёмом Гензеля не позволяет обратить (p_0, w_0) (0 успехов).

static bool test_full_state_inversion_analysis(uint64_t trials) {
    std::cout << "\n=== 6. Анализ обратимости при полной компрометации состояния S_1 (Full-State Inversion) ===\n";
    bool all_ok = true;

    // 6A. Полный комбинаторный анализ обращения g_0 -> g_1 при известном (p_1, g_1) на модели v1<uint16_t>
    constexpr uint32_t N16 = 65536U;
    uint16_t p0_fixed = 0x9E37U;
    uint16_t p1_fixed = p0_fixed, g_dummy = 0;
    (void)cldiff_fast(&p1_fixed, &g_dummy);

    std::vector<uint16_t> g1_of_g0(N16, 0);
    std::vector<uint16_t> preimage_count(N16, 0);

    for (uint32_t g0 = 0; g0 < N16; ++g0) {
        uint16_t p = p0_fixed;
        uint16_t g = static_cast<uint16_t>(g0);
        (void)cldiff_fast(&p, &g);
        g1_of_g0[g0] = g;
        ++preimage_count[g];
    }

    uint32_t goe_states = 0;
    uint32_t ambiguous_transitions = 0; // сколько реальных стартовых g0 имеют двойников g0' != g0 с тем же (p1, g1)
    uint16_t max_colliding_g0 = 0;

    for (uint32_t g = 0; g < N16; ++g) {
        if (preimage_count[g] == 0) ++goe_states;
        if (preimage_count[g] > max_colliding_g0) max_colliding_g0 = preimage_count[g];
    }
    for (uint32_t g0 = 0; g0 < N16; ++g0) {
        if (preimage_count[g1_of_g0[g0]] >= 2) ++ambiguous_transitions;
    }

    double goe_pct = 100.0 * static_cast<double>(goe_states) / static_cast<double>(N16);
    double ambig_pct = 100.0 * static_cast<double>(ambiguous_transitions) / static_cast<double>(N16);
    bool ok_6a = (goe_pct > 34.0 && goe_pct < 40.0) && (ambig_pct > 55.0);
    if (!ok_6a) all_ok = false;

    std::cout << "  [6A | v1: Полный компромисс (p_1, g_1) на 16-бит срезе g_0]:\n";
    std::cout << "       Автономный счётчик p_1 -> p_0 обратим по Гензелю (100%), НО отображение g_0 -> g_1 небиективно:\n";
    std::cout << "       Garden-of-Eden (0 прообразов g_0): " << std::fixed << std::setprecision(2) << goe_pct << "% | "
        << "Неоднозначных переходов (>=2 коллизий g_0): " << ambig_pct << "% (max=" << max_colliding_g0 << ") "
        << (ok_6a ? "[OK]\n" : "[FAIL]\n");

    // 6B. 64-битный тест: проверка 100% обратимости p_1 -> p_0 в v1 против 0% обратимости (p_1, g_1, w_1, x_1) -> (p_0, w_0) в v2/v3
    // даже когда атакующий снимает перекрёстный XOR последнего раунда (p_1 ^ x_1, w_1 ^ g_1) перед подъёмом Гензеля!
    uint64_t rng = 0xFEDCBA9876543210ULL;
    uint64_t v1_p0_recovered = 0;
    uint64_t v2_p0_recovered = 0, v2_w0_recovered = 0;
    uint64_t v3_p0_recovered = 0, v3_w0_recovered = 0;
    alignas(64) uint64_t blk[CLDIFF_H_V2_BLOCK_SIZE];

    for (uint64_t t = 0; t < trials; ++t) {
        uint64_t p0 = splitmix64(rng), g0 = splitmix64(rng), w0 = splitmix64(rng), x0 = splitmix64(rng);

        // v1: p_1 -> p_0 обязан восстанавливаться на 100%
        {
            uint64_t p1 = p0, g1 = g0;
            (void)cldiff_fast(&p1, &g1);
            if (invert_tfunc64(p1, 5ULL) == p0) ++v1_p0_recovered;
        }
        // v2: атакующий знает всё пост-состояние (p2, g2, w2, x2) и пытается обратить T-функцию напрямую и со снятием XOR
        {
            uint64_t p2 = p0, g2 = g0, w2 = w0, x2 = x0;
            cldiffv2_fast(&p2, &g2, &w2, &x2, blk);
            uint64_t cand_p = invert_tfunc64(p2 ^ x2, 5ULL);
            uint64_t cand_w = invert_tfunc64(w2 ^ g2, 5ULL);
            if (cand_p == p0 || invert_tfunc64(p2, 5ULL) == p0) ++v2_p0_recovered;
            if (cand_w == w0 || invert_tfunc64(w2, 5ULL) == w0) ++v2_w0_recovered;
        }
        // v3: атакующий знает всё пост-состояние (p3, g3, w3, x3) после 5 раундов и пытается обратить 5 раундов Гензелем
        {
            uint64_t p3 = p0, g3 = g0, w3 = w0, x3 = x0;
            (void)cldiffv3_fast(&p3, &g3, &w3, &x3);
            uint64_t cp = p3, cw = w3;
            for (int r = 0; r < 5; ++r) {
                cp = invert_tfunc64(cp ^ x3, 5ULL);
                cw = invert_tfunc64(cw ^ g3, 5ULL);
            }
            if (cp == p0 || invert_tfunc64(p3, 5ULL) == p0) ++v3_p0_recovered;
            if (cw == w0 || invert_tfunc64(w3, 5ULL) == w0) ++v3_w0_recovered;
        }
    }

    bool ok_6b = (v1_p0_recovered == trials) &&
        (v2_p0_recovered == 0 && v2_w0_recovered == 0) &&
        (v3_p0_recovered == 0 && v3_w0_recovered == 0);
    if (!ok_6b) all_ok = false;

    std::cout << "  [6B | 64-битная инверсия Гензеля при известном пост-состоянии (N=" << trials << ")]:\n";
    std::cout << "       v1 (автономный p_1 -> p_0): " << v1_p0_recovered << "/" << trials << " (100% обратимость счётчика p)\n";
    std::cout << "       v2 (сцепленный (p,g,w,x) -> (p_0, w_0)): p_0=" << v2_p0_recovered << "/" << trials
        << ", w_0=" << v2_w0_recovered << "/" << trials << "\n";
    std::cout << "       v3 (5-раундовый (p,g,w,x) -> (p_0, w_0)): p_0=" << v3_p0_recovered << "/" << trials
        << ", w_0=" << v3_w0_recovered << "/" << trials << " "
        << (ok_6b ? "[OK]\n" : "[FAIL]\n");

    return all_ok;
}

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    bool quick_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--quick") quick_mode = true;
    }

    const uint64_t bic_samples = quick_mode ? 65536ULL : 262144ULL;
    const uint64_t diff_samples = quick_mode ? 100000ULL : 500000ULL;
    const uint64_t lin64_samples = quick_mode ? 65536ULL : 262144ULL;
    const uint64_t inv64_samples = quick_mode ? 50000ULL : 200000ULL;

    std::cout << "====================================================================================\n";
    std::cout << " CLDiff Advanced Cryptanalysis Suite: BIC, Differentials, FWHT, Preimage & Inversion\n";
    std::cout << "====================================================================================\n";

    if (!selftest_math()) {
        std::cerr << "КРИТИЧЕСКАЯ ОШИБКА: Самопроверка математического ядра (Hensel Lifting / FWHT / Binomial) не пройдена!\n";
        return 2;
    }
    std::cout << "[Self-Test] 64-bit Hensel T-Function Inverter, Exact FWHT & Binomial(64, 0.5): PASSED\n\n";

    bool ok1 = test_strict_bic(bic_samples);
    bool ok2 = test_multibit_differentials(diff_samples);
    bool ok3 = test_walsh_spectrum_and_linear(lin64_samples);
    bool ok4 = test_exact_preimage_structure();
    bool ok5 = test_state_recovery_slices();
    bool ok6 = test_full_state_inversion_analysis(inv64_samples);

    bool all_passed = ok1 && ok2 && ok3 && ok4 && ok5 && ok6;
    std::cout << "====================================================================================\n";
    std::cout << " OVERALL RESULT: " << (all_passed ? "PASSED (0)" : "FAILED (1)") << "\n";
    std::cout << "====================================================================================\n";

    return all_passed ? 0 : 1;
}