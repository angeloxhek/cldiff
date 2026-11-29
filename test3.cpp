#include <iostream>
#include <iomanip>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <array>
#include <string>
#include <chrono>
#include <algorithm>
#include <utility>
#include <cstdlib>

#if defined(_MSC_VER)
#include <intrin.h>
#define CPP_STD_VER _MSVC_LANG
#else
#define CPP_STD_VER __cplusplus
#endif

#include "cldiff.h"

static_assert((CLDIFF_H_V2_BLOCK_SIZE& (CLDIFF_H_V2_BLOCK_SIZE - 1)) == 0,
    "CLDIFF_H_V2_BLOCK_SIZE must be a power of 2.");

#define NOMINMAX
#include <windows.h>

inline void boost_process() {
    HANDLE hProc = GetCurrentProcess();
    SetPriorityClass(hProc, HIGH_PRIORITY_CLASS);
    PROCESS_POWER_THROTTLING_STATE pt{};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    pt.StateMask = 0;
    SetProcessInformation(hProc, ProcessPowerThrottling, &pt, sizeof(pt));
    SetThreadAffinityMask(GetCurrentThread(), 1ULL);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}

inline int popcnt64(uint64_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed = 0x123456789ABCDEF0ULL) noexcept : s(seed) {}
    inline uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

struct BitCounter64 {
    uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0;
    uint32_t pending = 0;
    uint64_t counts[64] = { 0 };

    inline void reset() noexcept {
        b0 = b1 = b2 = b3 = b4 = b5 = 0;
        pending = 0;
        for (int j = 0; j < 64; ++j) counts[j] = 0;
    }

    inline void add(uint64_t x) noexcept {
        uint64_t c0 = b0 & x;  b0 ^= x;
        uint64_t c1 = b1 & c0; b1 ^= c0;
        uint64_t c2 = b2 & c1; b2 ^= c1;
        uint64_t c3 = b3 & c2; b3 ^= c2;
        uint64_t c4 = b4 & c3; b4 ^= c3;
        b5 ^= c4;
        if (++pending == 63) flush();
    }

    void flush() noexcept {
        if (pending == 0) return;
        for (int j = 0; j < 64; ++j) {
            uint64_t v = ((b0 >> j) & 1ULL)
                | (((b1 >> j) & 1ULL) << 1)
                | (((b2 >> j) & 1ULL) << 2)
                | (((b3 >> j) & 1ULL) << 3)
                | (((b4 >> j) & 1ULL) << 4)
                | (((b5 >> j) & 1ULL) << 5);
            counts[j] += v;
        }
        b0 = b1 = b2 = b3 = b4 = b5 = 0;
        pending = 0;
    }
};

bool selftest_bit_counter() {
    SplitMix64 rng(0xCAFEBABE12345678ULL);
    BitCounter64 fast_cnt;
    uint64_t ref_cnt[64] = { 0 };
    for (int i = 0; i < 300; ++i) fast_cnt.add(rng.next());
    fast_cnt.reset();
    for (int j = 0; j < 64; ++j) {
        if (fast_cnt.counts[j] != 0) return false;
    }
    for (int i = 0; i < 1000; ++i) {
        uint64_t v = rng.next();
        fast_cnt.add(v);
        for (int j = 0; j < 64; ++j) ref_cnt[j] += (v >> j) & 1ULL;
    }
    fast_cnt.flush();
    for (int j = 0; j < 64; ++j) {
        if (fast_cnt.counts[j] != ref_cnt[j]) return false;
    }
    return true;
}

double gamma_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (x < a + 1.0) {
        double ap = a;
        double del = 1.0 / a;
        double sum = del;
        for (int n = 1; n <= 200; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::abs(del) < std::abs(sum) * 1e-15) break;
        }
        double p = sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
        return std::max(0.0, 1.0 - p);
    }
    else {
        double b = x + 1.0 - a;
        double c = 1.0 / 1e-30;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 200; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::abs(d) < 1e-30) d = 1e-30;
            c = b + an / c;
            if (std::abs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::abs(del - 1.0) < 1e-15) break;
        }
        return std::max(0.0, std::min(1.0, h * std::exp(-x + a * std::log(x) - std::lgamma(a))));
    }
}

struct Chi2Result {
    double chi2_red;
    double p_value;
    int dof;
};

Chi2Result compute_binomial_chi2(const uint64_t hist[65], uint64_t total_samples) {
    double probs[65];
    probs[0] = std::ldexp(1.0, -64);
    for (int k = 1; k <= 64; ++k) {
        probs[k] = probs[k - 1] * static_cast<double>(64 - k + 1) / static_cast<double>(k);
    }
    std::vector<double> obs_bins;
    std::vector<double> exp_bins;
    double accum_obs = 0.0;
    double accum_exp = 0.0;
    for (int k = 0; k <= 64; ++k) {
        accum_obs += static_cast<double>(hist[k]);
        accum_exp += probs[k] * static_cast<double>(total_samples);
        if (accum_exp >= 10.0) {
            obs_bins.push_back(accum_obs);
            exp_bins.push_back(accum_exp);
            accum_obs = 0.0;
            accum_exp = 0.0;
        }
    }
    if (accum_exp > 0.0 && !exp_bins.empty()) {
        obs_bins.back() += accum_obs;
        exp_bins.back() += accum_exp;
    }
    double chi2 = 0.0;
    for (size_t i = 0; i < exp_bins.size(); ++i) {
        double diff = obs_bins[i] - exp_bins[i];
        chi2 += (diff * diff) / exp_bins[i];
    }
    int dof = (obs_bins.size() > 1) ? static_cast<int>(obs_bins.size() - 1) : 1;
    double p_val = gamma_q(0.5 * dof, 0.5 * chi2);
    return { chi2 / dof, p_val, dof };
}

inline double binomial_z(uint64_t count, uint64_t n) noexcept {
    double diff = std::abs(static_cast<double>(count) - 0.5 * static_cast<double>(n));
    return diff / (0.5 * std::sqrt(static_cast<double>(n)));
}

static double binomial_tail_p_approx(uint64_t count, uint64_t n) {
    if (n == 0) return 1.0;
    uint64_t k = (count <= n - count) ? count : (n - count);
    if (k * 2ULL >= n) return 1.0;

    const double ln2 = 0.69314718055994530941723212145818;
    double log_term = std::lgamma(static_cast<double>(n) + 1.0)
        - std::lgamma(static_cast<double>(k) + 1.0)
        - std::lgamma(static_cast<double>(n - k) + 1.0)
        - static_cast<double>(n) * ln2;

    if (log_term < -740.0) return 0.0;

    double max_term = std::exp(log_term);
    double sum = max_term;
    double term = max_term;

    for (uint64_t j = k; j > 0; --j) {
        double r = static_cast<double>(j) / static_cast<double>(n - j + 1);
        term *= r;
        sum += term;
        if (term < max_term * 1e-16) {
            if (r < 1.0) sum += term * (r / (1.0 - r));
            break;
        }
    }

    double p = 2.0 * sum;
    return (p > 1.0) ? 1.0 : p;
}

static constexpr uint64_t PREDECLARED_SEEDS[] = {
    0x123456789ABCDEF0ULL
};
static constexpr size_t NUM_SEEDS = sizeof(PREDECLARED_SEEDS) / sizeof(PREDECLARED_SEEDS[0]);
static constexpr uint64_t GLOBAL_TEST_FAMILIES = 18ULL * NUM_SEEDS;

static double bonferroni_p_approx(uint64_t worst_count, uint64_t n, uint64_t num_cells) {
    double p_single = binomial_tail_p_approx(worst_count, n);
    double p_bonf = p_single * static_cast<double>(num_cells * GLOBAL_TEST_FAMILIES);
    return (p_bonf > 1.0) ? 1.0 : p_bonf;
}

struct AlignedBlockArray {
    static_assert((CLDIFF_H_V2_BLOCK_SIZE * sizeof(uint64_t)) % 64 == 0,
        "Block size in bytes must be a multiple of 64 to preserve alignment across blocks.");

    std::vector<uint64_t> storage;
    size_t offset_words = 0;

    explicit AlignedBlockArray(size_t num_blocks)
        : storage(num_blocks* static_cast<size_t>(CLDIFF_H_V2_BLOCK_SIZE) + 8, 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(storage.data());
        const uintptr_t aligned = (addr + 63ULL) & ~static_cast<uintptr_t>(63ULL);
        offset_words = static_cast<size_t>((aligned - addr) / sizeof(uint64_t));
    }

    inline uint64_t* block(size_t idx) noexcept {
        return storage.data() + offset_words + idx * static_cast<size_t>(CLDIFF_H_V2_BLOCK_SIZE);
    }
};

static bool selftest_math_and_api() {
    auto exact_poisson_q = [](int a, double x) -> double {
        double term = 1.0, sum = 1.0;
        for (int k = 1; k < a; ++k) {
            term *= x / static_cast<double>(k);
            sum += term;
        }
        return std::exp(-x) * sum;
        };

    if (std::abs(gamma_q(1.0, 1.0) - exact_poisson_q(1, 1.0)) > 1e-12) return false;
    if (std::abs(gamma_q(1.0, 25.0) - exact_poisson_q(1, 25.0)) / exact_poisson_q(1, 25.0) > 1e-9) return false;
    if (std::abs(gamma_q(18.0, 18.0) - exact_poisson_q(18, 18.0)) > 1e-12) return false;
    const double ref_tail = exact_poisson_q(18, 60.0);
    if (std::abs(gamma_q(18.0, 60.0) - ref_tail) / ref_tail > 1e-9) return false;

    if (std::abs(binomial_tail_p_approx(1, 10) - (22.0 / 1024.0)) > 1e-12) return false;
    if (std::abs(binomial_tail_p_approx(2, 60) - std::ldexp(3662.0, -60)) / std::ldexp(3662.0, -60) > 1e-12) return false;

    const double p_k0 = binomial_tail_p_approx(7800, 16384);
    const double p_k1 = binomial_tail_p_approx(7799, 16384);
    const double p_k2 = binomial_tail_p_approx(7798, 16384);
    const double ratio_num = (p_k0 - p_k1) / (p_k1 - p_k2);
    const double ratio_ref = static_cast<double>(16384 - 7800 + 1) / 7800.0;
    if (std::abs(ratio_num - ratio_ref) / ratio_ref > 1e-9) return false;

    uint64_t p1 = 1, g1 = 2, w1 = 3, x1 = 4;
    uint64_t p2 = 1, g2 = 2, w2 = 3, x2 = 4;
    if (cldiff(&p1, &g1) != cldiff_fast(&p2, &g2)) return false;
    if (p1 != p2 || g1 != g2) return false;

    if (cldiffv3(&p1, &g1, &w1, &x1) != cldiffv3_fast(&p2, &g2, &w2, &x2)) return false;
    if (p1 != p2 || g1 != g2 || w1 != w2 || x1 != x2) return false;

    AlignedBlockArray b_safe(1), b_fast(1);
    cldiffv2(&p1, &g1, &w1, &x1, b_safe.block(0));
    cldiffv2_fast(&p2, &g2, &w2, &x2, b_fast.block(0));
    if (p1 != p2 || g1 != g2 || w1 != w2 || x1 != x2) return false;
    for (size_t i = 0; i < CLDIFF_H_V2_BLOCK_SIZE; ++i) {
        if (b_safe.block(0)[i] != b_fast.block(0)[i]) return false;
    }
    return true;
}

bool run_sac_v1(const char* label, uint64_t samples, int steps, uint64_t seed) {
    constexpr int STATE_BITS = 128;
    const char* in_names[2] = { "p", "g" };
    std::vector<BitCounter64> out_matrix(STATE_BITS);
    std::vector<BitCounter64> st_p_matrix(STATE_BITS);
    std::vector<BitCounter64> st_g_matrix(STATE_BITS);
    uint64_t per_bit_count[STATE_BITS] = { 0 };
    uint64_t hist[STATE_BITS][65] = { { 0 } };
    uint64_t total_out_flipped = 0;
    uint64_t total_st_g_flipped = 0;
    int min_flipped = 64, max_flipped = 0;
    uint64_t zero_deltas = 0;

    SplitMix64 rng(seed ^ (static_cast<uint64_t>(steps) * 0x9E3779B97F4A7C15ULL));
    auto start = std::chrono::steady_clock::now();

    for (uint64_t s = 0; s < samples; ++s) {
        uint64_t p0 = rng.next();
        uint64_t g0 = rng.next();
        uint64_t p_ref = p0, g_ref = g0;
        uint64_t out_ref = 0;
        for (int r = 0; r < steps; ++r) out_ref = cldiff_fast(&p_ref, &g_ref);

        unsigned int bit_pos = static_cast<unsigned int>(s & 127ULL);
        uint64_t p1 = p0, g1 = g0;
        uint64_t mask = 1ULL << (bit_pos & 63);
        if (bit_pos < 64) p1 ^= mask;
        else              g1 ^= mask;

        uint64_t out_mod = 0;
        for (int r = 0; r < steps; ++r) out_mod = cldiff_fast(&p1, &g1);

        uint64_t d_out = out_ref ^ out_mod;
        uint64_t dp = p_ref ^ p1;
        uint64_t dg = g_ref ^ g1;

        out_matrix[bit_pos].add(d_out);
        st_p_matrix[bit_pos].add(dp);
        st_g_matrix[bit_pos].add(dg);
        per_bit_count[bit_pos]++;

        int w_out = popcnt64(d_out);
        total_out_flipped += w_out;
        total_st_g_flipped += popcnt64(dg);
        hist[bit_pos][w_out]++;
        if (w_out == 0) zero_deltas++;
        if (w_out < min_flipped) min_flipped = w_out;
        if (w_out > max_flipped) max_flipped = w_out;
    }

    for (int b = 0; b < STATE_BITS; ++b) {
        out_matrix[b].flush();
        st_p_matrix[b].flush();
        st_g_matrix[b].flush();
    }

    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    double max_out_z = -1.0;
    uint64_t worst_out_cnt = per_bit_count[0] / 2, worst_out_n = per_bit_count[0];
    int worst_in = 0, worst_out = 0;
    bool tfunc_structure_ok = true;

    for (int i = 0; i < STATE_BITS; ++i) {
        uint64_t n_i = per_bit_count[i];
        for (int j = 0; j < 64; ++j) {
            uint64_t c = out_matrix[i].counts[j];
            double z = binomial_z(c, n_i);
            if (z > max_out_z) {
                max_out_z = z;
                worst_out_cnt = c;
                worst_out_n = n_i;
                worst_in = i;
                worst_out = j;
            }
            uint64_t cp = st_p_matrix[i].counts[j];
            if (i >= 64) {
                if (cp != 0) tfunc_structure_ok = false;
            }
            else {
                if (j < i && cp != 0) tfunc_structure_ok = false;
                if (j == i && cp != n_i) tfunc_structure_ok = false;
            }
        }
    }

    double avg_out_sac = static_cast<double>(total_out_flipped) / static_cast<double>(samples);
    double avg_st_sac_g = static_cast<double>(total_st_g_flipped) / static_cast<double>(samples);

    Chi2Result chi2_res = { 0.0, 1.0, 1 };
    for (int i = 0; i < STATE_BITS; ++i) {
        Chi2Result cur = compute_binomial_chi2(hist[i], per_bit_count[i]);
        if (cur.p_value < chi2_res.p_value || (cur.p_value == chi2_res.p_value && cur.chi2_red > chi2_res.chi2_red)) {
            chi2_res = cur;
        }
    }

    double p_bonf_out = bonferroni_p_approx(worst_out_cnt, worst_out_n, 128ULL * 64ULL);
    double p_bonf_chi2 = chi2_res.p_value * static_cast<double>(STATE_BITS * GLOBAL_TEST_FAMILIES);
    if (p_bonf_chi2 > 1.0) p_bonf_chi2 = 1.0;

    printf("  %-14s | %6.4f/64 (p_bonf=%.1e) | %2d / %2d (col:%llu) | %s[%2d]->b%-2d (%4.2f sig)      | %4.2f (p=%.1e) | State(diag): g'=%.2f/64, T-tri:%s [%.1f s]\n",
        label, avg_out_sac, p_bonf_out, min_flipped, max_flipped, (unsigned long long)zero_deltas,
        in_names[worst_in / 64], worst_in % 64, worst_out, max_out_z,
        chi2_res.chi2_red, p_bonf_chi2,
        avg_st_sac_g, tfunc_structure_ok ? "OK" : "FAIL", elapsed);

    return (zero_deltas == 0) && tfunc_structure_ok && (p_bonf_out >= 1e-4) && (p_bonf_chi2 >= 1e-4);
}

bool run_sac_v2(const char* label, uint64_t trials_per_bit, int steps, uint64_t seed) {
    constexpr int STATE_BITS = 256;
    const char* in_names[4] = { "p", "g", "w", "x" };
    const uint64_t total_indep_pairs = trials_per_bit * STATE_BITS;
    const uint64_t total_words = total_indep_pairs * CLDIFF_H_V2_BLOCK_SIZE;

    std::vector<BitCounter64> word_mat(CLDIFF_H_V2_BLOCK_SIZE);
    BitCounter64 st_mat[4];
    std::vector<std::array<uint64_t, 65>> hist_words(CLDIFF_H_V2_BLOCK_SIZE, { 0 });
    uint64_t total_block_flipped = 0;
    uint64_t total_state_flipped = 0;
    int min_flipped = 64, max_flipped = 0;
    uint64_t zero_deltas = 0;

    double max_out_z = -1.0;
    uint64_t worst_out_cnt = trials_per_bit / 2;
    int worst_in = 0, worst_word = 0, worst_out = 0;
    double max_st_z = -1.0;

    alignas(64) uint64_t block_ref[CLDIFF_H_V2_BLOCK_SIZE];
    alignas(64) uint64_t block_mod[CLDIFF_H_V2_BLOCK_SIZE];

    SplitMix64 rng(seed ^ (static_cast<uint64_t>(steps) * 0xBF58476D1CE4E5B9ULL));
    auto start = std::chrono::steady_clock::now();
    Chi2Result worst_chi2 = { 0.0, 1.0, 1 };

    for (int bit_pos = 0; bit_pos < STATE_BITS; ++bit_pos) {
        for (size_t w = 0; w < CLDIFF_H_V2_BLOCK_SIZE; ++w) {
            word_mat[w].reset();
            hist_words[w].fill(0);
        }
        for (int w = 0; w < 4; ++w) st_mat[w].reset();
        uint64_t mask = 1ULL << (bit_pos & 63);

        for (uint64_t t = 0; t < trials_per_bit; ++t) {
            uint64_t p0 = rng.next(), g0 = rng.next(), w0 = rng.next(), x0 = rng.next();
            uint64_t p_ref = p0, g_ref = g0, w_ref = w0, x_ref = x0;
            for (int r = 0; r < steps; ++r) cldiffv2_fast(&p_ref, &g_ref, &w_ref, &x_ref, block_ref);

            uint64_t p1 = p0, g1 = g0, w1 = w0, x1 = x0;
            if (bit_pos < 64)       p1 ^= mask;
            else if (bit_pos < 128) g1 ^= mask;
            else if (bit_pos < 192) w1 ^= mask;
            else                    x1 ^= mask;

            for (int r = 0; r < steps; ++r) cldiffv2_fast(&p1, &g1, &w1, &x1, block_mod);

            uint64_t dp = p_ref ^ p1, dg = g_ref ^ g1, dw = w_ref ^ w1, dx = x_ref ^ x1;
            st_mat[0].add(dp);
            st_mat[1].add(dg);
            st_mat[2].add(dw);
            st_mat[3].add(dx);
            total_state_flipped += popcnt64(dp) + popcnt64(dg) + popcnt64(dw) + popcnt64(dx);

            for (size_t w = 0; w < CLDIFF_H_V2_BLOCK_SIZE; ++w) {
                uint64_t d = block_ref[w] ^ block_mod[w];
                word_mat[w].add(d);
                int pop = popcnt64(d);
                hist_words[w][pop]++;
                total_block_flipped += pop;
                if (pop == 0) zero_deltas++;
                if (pop < min_flipped) min_flipped = pop;
                if (pop > max_flipped) max_flipped = pop;
            }
        }

        for (size_t w = 0; w < CLDIFF_H_V2_BLOCK_SIZE; ++w) {
            word_mat[w].flush();
            for (int j = 0; j < 64; ++j) {
                uint64_t c = word_mat[w].counts[j];
                double z = binomial_z(c, trials_per_bit);
                if (z > max_out_z) {
                    max_out_z = z;
                    worst_out_cnt = c;
                    worst_in = bit_pos;
                    worst_word = static_cast<int>(w);
                    worst_out = j;
                }
            }
        }

        for (size_t w = 0; w < CLDIFF_H_V2_BLOCK_SIZE; ++w) {
            Chi2Result cur = compute_binomial_chi2(hist_words[w].data(), trials_per_bit);
            if (cur.p_value < worst_chi2.p_value || (cur.p_value == worst_chi2.p_value && cur.chi2_red > worst_chi2.chi2_red)) {
                worst_chi2 = cur;
            }
        }

        for (int w = 0; w < 4; ++w) {
            st_mat[w].flush();
            for (int j = 0; j < 64; ++j) {
                uint64_t sc = st_mat[w].counts[j];
                double zs = binomial_z(sc, trials_per_bit);
                if (zs > max_st_z) max_st_z = zs;
            }
        }
    }

    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    double avg_out_sac = static_cast<double>(total_block_flipped) / static_cast<double>(total_words);
    double avg_st_sac = static_cast<double>(total_state_flipped) / static_cast<double>(total_indep_pairs);

    constexpr uint64_t TENSOR_CELLS = static_cast<uint64_t>(CLDIFF_H_V2_BLOCK_SIZE) * STATE_BITS * 64ULL;
    double p_bonf_out = bonferroni_p_approx(worst_out_cnt, trials_per_bit, TENSOR_CELLS);
    double p_bonf_chi2 = worst_chi2.p_value * static_cast<double>(STATE_BITS * CLDIFF_H_V2_BLOCK_SIZE * GLOBAL_TEST_FAMILIES);
    if (p_bonf_chi2 > 1.0) p_bonf_chi2 = 1.0;

    printf("  %-14s | %6.4f/64 (p_bonf=%.1e) | %2d / %2d (col:%llu) | %s[%2d]->w%03d.b%-2d (%4.2f sig) | %4.2f (p=%.1e) | State(diag): %6.2f/256 (max %.2fsig) [%.1f s]\n",
        label, avg_out_sac, p_bonf_out, min_flipped, max_flipped, (unsigned long long)zero_deltas,
        in_names[worst_in / 64], worst_in % 64, worst_word, worst_out, max_out_z,
        worst_chi2.chi2_red, p_bonf_chi2,
        avg_st_sac, max_st_z, elapsed);

    return (zero_deltas == 0) && (p_bonf_out >= 1e-4) && (p_bonf_chi2 >= 1e-4);
}

bool run_sac_v3(const char* label, uint64_t samples, int steps, uint64_t seed) {
    constexpr int STATE_BITS = 256;
    const char* in_names[4] = { "p", "g", "w", "x" };
    std::vector<BitCounter64> out_matrix(STATE_BITS);
    std::vector<BitCounter64> st_mat[4];
    for (int w = 0; w < 4; ++w) st_mat[w].resize(STATE_BITS);

    uint64_t per_bit_count[STATE_BITS] = { 0 };
    uint64_t hist[STATE_BITS][65] = { { 0 } };
    uint64_t total_out_flipped = 0;
    uint64_t total_state_flipped = 0;
    int min_flipped = 64, max_flipped = 0;
    uint64_t zero_deltas = 0;

    SplitMix64 rng(seed ^ (static_cast<uint64_t>(steps) * 0x94D049BB133111EBULL));
    auto start = std::chrono::steady_clock::now();

    for (uint64_t s = 0; s < samples; ++s) {
        uint64_t p0 = rng.next(), g0 = rng.next(), w0 = rng.next(), x0 = rng.next();
        uint64_t p_ref = p0, g_ref = g0, w_ref = w0, x_ref = x0;
        uint64_t out_ref = 0;
        for (int r = 0; r < steps; ++r) out_ref = cldiffv3_fast(&p_ref, &g_ref, &w_ref, &x_ref);

        unsigned int bit_pos = static_cast<unsigned int>(s & 255ULL);
        uint64_t p1 = p0, g1 = g0, w1 = w0, x1 = x0;
        uint64_t mask = 1ULL << (bit_pos & 63);
        if (bit_pos < 64)       p1 ^= mask;
        else if (bit_pos < 128) g1 ^= mask;
        else if (bit_pos < 192) w1 ^= mask;
        else                    x1 ^= mask;

        uint64_t out_mod = 0;
        for (int r = 0; r < steps; ++r) out_mod = cldiffv3_fast(&p1, &g1, &w1, &x1);

        uint64_t d_out = out_ref ^ out_mod;
        uint64_t dp = p_ref ^ p1, dg = g_ref ^ g1, dw = w_ref ^ w1, dx = x_ref ^ x1;

        out_matrix[bit_pos].add(d_out);
        st_mat[0][bit_pos].add(dp);
        st_mat[1][bit_pos].add(dg);
        st_mat[2][bit_pos].add(dw);
        st_mat[3][bit_pos].add(dx);
        per_bit_count[bit_pos]++;

        int w_out = popcnt64(d_out);
        int w_st = popcnt64(dp) + popcnt64(dg) + popcnt64(dw) + popcnt64(dx);
        total_out_flipped += w_out;
        total_state_flipped += w_st;
        hist[bit_pos][w_out]++;
        if (w_out == 0) zero_deltas++;
        if (w_out < min_flipped) min_flipped = w_out;
        if (w_out > max_flipped) max_flipped = w_out;
    }

    for (int b = 0; b < STATE_BITS; ++b) {
        out_matrix[b].flush();
        for (int w = 0; w < 4; ++w) st_mat[w][b].flush();
    }

    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    double max_out_z = -1.0;
    uint64_t worst_out_cnt = per_bit_count[0] / 2, worst_out_n = per_bit_count[0];
    int worst_in = 0, worst_out = 0;
    double max_st_z = -1.0;

    for (int i = 0; i < STATE_BITS; ++i) {
        uint64_t n_i = per_bit_count[i];
        for (int j = 0; j < 64; ++j) {
            uint64_t c = out_matrix[i].counts[j];
            double z = binomial_z(c, n_i);
            if (z > max_out_z) {
                max_out_z = z;
                worst_out_cnt = c;
                worst_out_n = n_i;
                worst_in = i;
                worst_out = j;
            }
            for (int w = 0; w < 4; ++w) {
                uint64_t sc = st_mat[w][i].counts[j];
                double zs = binomial_z(sc, n_i);
                if (zs > max_st_z) max_st_z = zs;
            }
        }
    }

    double avg_out_sac = static_cast<double>(total_out_flipped) / static_cast<double>(samples);
    double avg_st_sac = static_cast<double>(total_state_flipped) / static_cast<double>(samples);

    Chi2Result chi2_res = { 0.0, 1.0, 1 };
    for (int i = 0; i < STATE_BITS; ++i) {
        Chi2Result cur = compute_binomial_chi2(hist[i], per_bit_count[i]);
        if (cur.p_value < chi2_res.p_value || (cur.p_value == chi2_res.p_value && cur.chi2_red > chi2_res.chi2_red)) {
            chi2_res = cur;
        }
    }

    double p_bonf_out = bonferroni_p_approx(worst_out_cnt, worst_out_n, 256ULL * 64ULL);
    double p_bonf_chi2 = chi2_res.p_value * static_cast<double>(STATE_BITS * GLOBAL_TEST_FAMILIES);
    if (p_bonf_chi2 > 1.0) p_bonf_chi2 = 1.0;

    printf("  %-14s | %6.4f/64 (p_bonf=%.1e) | %2d / %2d (col:%llu) | %s[%2d]->b%-2d (%4.2f sig)      | %4.2f (p=%.1e) | State(diag): %6.2f/256 (max %.2fsig) [%.1f s]\n",
        label, avg_out_sac, p_bonf_out, min_flipped, max_flipped, (unsigned long long)zero_deltas,
        in_names[worst_in / 64], worst_in % 64, worst_out, max_out_z,
        chi2_res.chi2_red, p_bonf_chi2,
        avg_st_sac, max_st_z, elapsed);

    return (zero_deltas == 0) && (p_bonf_out >= 1e-4) && (p_bonf_chi2 >= 1e-4);
}

static bool run_sparse_sac_test() {
    printf("\n  --- Low-Entropy / Sparse State Test (Exhaustive over Bounded Hamming Weight) ---\n");
    printf("  Note: Cell rates are aggregated across all sparse base states; Pair HW tracks individual pair bounds.\n");
    bool all_ok = true;

    // V1
    {
        std::vector<std::array<uint64_t, 2>> bases;
        bases.reserve(8257);
        bases.push_back({ 0ULL, 0ULL });
        for (int i = 0; i < 128; ++i) {
            std::array<uint64_t, 2> s = { 0ULL, 0ULL };
            s[i / 64] |= (1ULL << (i % 64));
            bases.push_back(s);
            for (int j = i + 1; j < 128; ++j) {
                std::array<uint64_t, 2> s2 = s;
                s2[j / 64] |= (1ULL << (j % 64));
                bases.push_back(s2);
            }
        }

        uint64_t zero_deltas = 0;
        int min_pair_hw = 64, max_pair_hw = 0;
        const size_t N = bases.size();
        std::vector<uint64_t> ref_out(N);

        for (size_t b = 0; b < N; ++b) {
            uint64_t p = bases[b][0], g = bases[b][1];
            ref_out[b] = cldiff_fast(&p, &g);
        }

        double min_rate = 1.0, max_rate = 0.0, sum_rate = 0.0;
        for (int bit = 0; bit < 128; ++bit) {
            BitCounter64 bc;
            bc.reset();
            for (size_t b = 0; b < N; ++b) {
                uint64_t st[2] = { bases[b][0], bases[b][1] };
                st[bit / 64] ^= (1ULL << (bit % 64));
                uint64_t out_m = cldiff_fast(&st[0], &st[1]);
                uint64_t d = ref_out[b] ^ out_m;
                if (d == 0) zero_deltas++;
                int hw = popcnt64(d);
                if (hw < min_pair_hw) min_pair_hw = hw;
                if (hw > max_pair_hw) max_pair_hw = hw;
                bc.add(d);
            }
            bc.flush();
            for (int j = 0; j < 64; ++j) {
                double r = static_cast<double>(bc.counts[j]) / static_cast<double>(N);
                if (r < min_rate) min_rate = r;
                if (r > max_rate) max_rate = r;
                sum_rate += r;
            }
        }

        double avg_sac = sum_rate / 128.0;
        bool ok = (zero_deltas == 0) && (min_pair_hw >= 1) && (min_rate >= 0.40) && (max_rate <= 0.60);
        printf("  V1 Sparse (Weights 0..2, %5zu bases): Avg=%6.4f/64 | Cell rate:[%.4f..%.4f] (eng:[0.40..0.60]) | Pair HW:[%2d..%2d] | Col:%llu [%s]\n",
            N, avg_sac, min_rate, max_rate, min_pair_hw, max_pair_hw, (unsigned long long)zero_deltas, ok ? "OK" : "FAIL");
        all_ok &= ok;
    }

    // V2
    {
        std::vector<std::array<uint64_t, 4>> bases;
        bases.reserve(257);
        bases.push_back({ 0ULL, 0ULL, 0ULL, 0ULL });
        for (int i = 0; i < 256; ++i) {
            std::array<uint64_t, 4> s = { 0ULL, 0ULL, 0ULL, 0ULL };
            s[i / 64] |= (1ULL << (i % 64));
            bases.push_back(s);
        }

        const size_t N = bases.size();
        AlignedBlockArray ref_blocks(N);
        for (size_t b = 0; b < N; ++b) {
            uint64_t p = bases[b][0], g = bases[b][1], w = bases[b][2], x = bases[b][3];
            cldiffv2_fast(&p, &g, &w, &x, ref_blocks.block(b));
        }

        uint64_t zero_deltas = 0;
        int min_pair_hw = 64, max_pair_hw = 0;
        double min_rate = 1.0, max_rate = 0.0, sum_rate = 0.0;
        std::vector<BitCounter64> word_bc(CLDIFF_H_V2_BLOCK_SIZE);

        for (int bit = 0; bit < 256; ++bit) {
            for (size_t w_idx = 0; w_idx < CLDIFF_H_V2_BLOCK_SIZE; ++w_idx) {
                word_bc[w_idx].reset();
            }

            for (size_t b = 0; b < N; ++b) {
                uint64_t st[4] = { bases[b][0], bases[b][1], bases[b][2], bases[b][3] };
                st[bit / 64] ^= (1ULL << (bit % 64));
                alignas(64) uint64_t out_m[CLDIFF_H_V2_BLOCK_SIZE];
                cldiffv2_fast(&st[0], &st[1], &st[2], &st[3], out_m);
                const uint64_t* ref_ptr = ref_blocks.block(b);

                for (size_t w_idx = 0; w_idx < CLDIFF_H_V2_BLOCK_SIZE; ++w_idx) {
                    uint64_t d = ref_ptr[w_idx] ^ out_m[w_idx];
                    if (d == 0) zero_deltas++;
                    int hw = popcnt64(d);
                    if (hw < min_pair_hw) min_pair_hw = hw;
                    if (hw > max_pair_hw) max_pair_hw = hw;
                    word_bc[w_idx].add(d);
                }
            }

            for (size_t w_idx = 0; w_idx < CLDIFF_H_V2_BLOCK_SIZE; ++w_idx) {
                word_bc[w_idx].flush();
                for (int out_b = 0; out_b < 64; ++out_b) {
                    double r = static_cast<double>(word_bc[w_idx].counts[out_b]) / static_cast<double>(N);
                    if (r < min_rate) min_rate = r;
                    if (r > max_rate) max_rate = r;
                    sum_rate += r;
                }
            }
        }

        double avg_sac = sum_rate / (256.0 * static_cast<double>(CLDIFF_H_V2_BLOCK_SIZE));
        bool ok = (zero_deltas == 0) && (min_pair_hw >= 1) && (min_rate >= 0.15) && (max_rate <= 0.85);
        printf("  V2 Sparse (Weights 0..1, %5zu bases): Avg=%6.4f/64 | Cell rate:[%.4f..%.4f] (eng:[0.15..0.85]) | Pair HW:[%2d..%2d] | Col:%llu [%s]\n",
            N, avg_sac, min_rate, max_rate, min_pair_hw, max_pair_hw, (unsigned long long)zero_deltas, ok ? "OK" : "FAIL");
        all_ok &= ok;
    }

    // V3
    {
        std::vector<std::array<uint64_t, 4>> bases;
        bases.reserve(32897);
        bases.push_back({ 0ULL, 0ULL, 0ULL, 0ULL });
        for (int i = 0; i < 256; ++i) {
            std::array<uint64_t, 4> s = { 0ULL, 0ULL, 0ULL, 0ULL };
            s[i / 64] |= (1ULL << (i % 64));
            bases.push_back(s);
            for (int j = i + 1; j < 256; ++j) {
                std::array<uint64_t, 4> s2 = s;
                s2[j / 64] |= (1ULL << (j % 64));
                bases.push_back(s2);
            }
        }

        const size_t N = bases.size();
        std::vector<uint64_t> ref_out(N);
        for (size_t b = 0; b < N; ++b) {
            uint64_t p = bases[b][0], g = bases[b][1], w = bases[b][2], x = bases[b][3];
            ref_out[b] = cldiffv3_fast(&p, &g, &w, &x);
        }

        uint64_t zero_deltas = 0;
        int min_pair_hw = 64, max_pair_hw = 0;
        double min_rate = 1.0, max_rate = 0.0, sum_rate = 0.0;

        for (int bit = 0; bit < 256; ++bit) {
            BitCounter64 bc;
            bc.reset();
            for (size_t b = 0; b < N; ++b) {
                uint64_t st[4] = { bases[b][0], bases[b][1], bases[b][2], bases[b][3] };
                st[bit / 64] ^= (1ULL << (bit % 64));
                uint64_t out_m = cldiffv3_fast(&st[0], &st[1], &st[2], &st[3]);
                uint64_t d = ref_out[b] ^ out_m;
                if (d == 0) zero_deltas++;
                int hw = popcnt64(d);
                if (hw < min_pair_hw) min_pair_hw = hw;
                if (hw > max_pair_hw) max_pair_hw = hw;
                bc.add(d);
            }
            bc.flush();
            for (int j = 0; j < 64; ++j) {
                double r = static_cast<double>(bc.counts[j]) / static_cast<double>(N);
                if (r < min_rate) min_rate = r;
                if (r > max_rate) max_rate = r;
                sum_rate += r;
            }
        }

        double avg_sac = sum_rate / 256.0;
        bool ok = (zero_deltas == 0) && (min_pair_hw >= 1) && (min_rate >= 0.45) && (max_rate <= 0.55);
        printf("  V3 Sparse (Weights 0..2, %5zu bases): Avg=%6.4f/64 | Cell rate:[%.4f..%.4f] (eng:[0.45..0.55]) | Pair HW:[%2d..%2d] | Col:%llu [%s]\n",
            N, avg_sac, min_rate, max_rate, min_pair_hw, max_pair_hw, (unsigned long long)zero_deltas, ok ? "OK" : "FAIL");
        all_ok &= ok;
    }

    return all_ok;
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    boost_process();

    if (!selftest_bit_counter() || !selftest_math_and_api()) {
        printf("INTERNAL ERROR: Self-test (BitCounter64 / math tails / API equivalence) failed!\n");
        return 2;
    }

    bool quick_mode = (argc > 1 && std::string(argv[1]) == "--quick");
    constexpr uint64_t FULL_SCALAR_SAMPLES = 100000000ULL;
    constexpr uint64_t QUICK_SCALAR_SAMPLES = 10000128ULL;
    static_assert(FULL_SCALAR_SAMPLES % 256ULL == 0 && QUICK_SCALAR_SAMPLES % 256ULL == 0,
        "Scalar sample counts must be divisible by 256 for equal per-bit sample sizes.");

    const uint64_t SCALAR_SAMPLES = quick_mode ? QUICK_SCALAR_SAMPLES : FULL_SCALAR_SAMPLES;
    const uint64_t V2_TRIALS_BIT = quick_mode ? 2048ULL : 16384ULL;

    printf("============================================================================================================================\n");
    printf("  CLDiff — SAC & Delta Hamming-Weight Distribution Test (Approx. Bonferroni-adjusted p-values, nominal alpha = 1e-4)\n");
    printf("  Mode           : %s (%zu predeclared seed(s), C++ std=%ld)\n",
        quick_mode ? "QUICK (CI)" : "FULL", NUM_SEEDS, static_cast<long>(CPP_STD_VER));
    printf("  Probabilistic  : Output Bit-SAC Matrix (p_bonf >= 1e-4) & Conditional Delta-Weight Chi2 per (in_bit[, word]) (p_bonf >= 1e-4)\n");
    printf("  Sampled Checks : Zero 64-bit Word Deltas = 0 (col:0) & Sampled V1 T-Function Upper-Triangular Invariant\n");
    printf("  Exhaustive     : Deterministic Low-Entropy Sparse Engineering Bounds (Weights 0..2 for V1/V3, 0..1 for V2)\n");
    printf("  Diagnostic Only: State Transition Diffusion (marked 'State(diag)').\n");
    if (!quick_mode) {
        printf("  SAC Sensitivity: Approx. per-cell SAC rejection threshold |80%%-power MDB| from p=0.50 (normal approx.):\n");
        printf("                   V1: +/-0.0035 |+/-0.0040|  |  V2: +/-0.0281 |+/-0.0314|  |  V3: +/-0.0050 |+/-0.0057|\n");
    }
    printf("============================================================================================================================\n");

    bool passed = true;

    for (size_t s_idx = 0; s_idx < NUM_SEEDS; ++s_idx) {
        uint64_t seed = PREDECLARED_SEEDS[s_idx];
        if (NUM_SEEDS > 1) {
            printf("  [Seed %zu/%zu: 0x%016llX]\n", s_idx + 1, NUM_SEEDS, (unsigned long long)seed);
        }

        passed &= run_sac_v1("V1 (Warmup 0)", SCALAR_SAMPLES, 1, seed ^ 0x01ULL);
        passed &= run_sac_v1("V1 (Warmup 1)", SCALAR_SAMPLES, 2, seed ^ 0x02ULL);
        passed &= run_sac_v1("V1 (Warmup 4)", SCALAR_SAMPLES, 5, seed ^ 0x03ULL);
        printf("----------------------------------------------------------------------------------------------------------------------------\n");

        passed &= run_sac_v2("V2 (Warmup 0)", V2_TRIALS_BIT, 1, seed ^ 0x11ULL);
        passed &= run_sac_v2("V2 (Warmup 1)", V2_TRIALS_BIT, 2, seed ^ 0x12ULL);
        passed &= run_sac_v2("V2 (Warmup 4)", V2_TRIALS_BIT, 5, seed ^ 0x13ULL);
        printf("----------------------------------------------------------------------------------------------------------------------------\n");

        passed &= run_sac_v3("V3 (Warmup 0)", SCALAR_SAMPLES, 1, seed ^ 0x21ULL);
        passed &= run_sac_v3("V3 (Warmup 1)", SCALAR_SAMPLES, 2, seed ^ 0x22ULL);
        passed &= run_sac_v3("V3 (Warmup 4)", SCALAR_SAMPLES, 5, seed ^ 0x23ULL);
        printf("============================================================================================================================\n");
    }

    passed &= run_sparse_sac_test();

    printf("============================================================================================================================\n");
    printf("  OVERALL RESULT: %s\n", passed ? "PASSED (0)" : "FAILED (1)");
    printf("============================================================================================================================\n");

    return passed ? 0 : 1;
}