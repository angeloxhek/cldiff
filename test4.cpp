#include <iostream>
#include <iomanip>
#include <vector>
#include <array>
#include <cstdint>
#include <cmath>
#include <bit>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <string>
#include <omp.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cldiff.h"

enum class Verdict : int {
    OK = 0,
    WARN = 1,
    FAIL = 2
};

static inline Verdict merge_verdict(Verdict a, Verdict b) noexcept {
    return (static_cast<int>(a) >= static_cast<int>(b)) ? a : b;
}

static inline const char* verdict_str(Verdict v) noexcept {
    switch (v) {
    case Verdict::OK:   return "[OK]";
    case Verdict::WARN: return "[WARN]";
    case Verdict::FAIL: return "[FAIL]";
    default:            return "[UNKNOWN]";
    }
}

static inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double igamma_series(double a, double x) noexcept {
    if (x <= 0.0) return 0.0;
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= 1000; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
    }
    return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

static double igamma_cf(double a, double x) noexcept {
    const double FPMIN = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / FPMIN;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 1000; ++i) {
        double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < FPMIN) d = FPMIN;
        c = b + an / c;
        if (std::fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-15) break;
    }
    return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
}

static double chi2_p_value(double chi2, int df) noexcept {
    if (chi2 <= 0.0 || df <= 0) return 1.0;
    double a = 0.5 * static_cast<double>(df);
    double x = 0.5 * chi2;
    if (x < a + 1.0) {
        return std::clamp(1.0 - igamma_series(a, x), 0.0, 1.0);
    }
    else {
        return std::clamp(igamma_cf(a, x), 0.0, 1.0);
    }
}

// ----------------------------------------------------------------------------
// Быстрое вычисление ранга бинарной матрицы 64x64 над полем Галуа F_2
// ----------------------------------------------------------------------------
// Прямая индексация базиса по позиции младшего установленного бита (ctz).
// Каждый вектор проходит не более чем через 64 операции XOR без вложенного
// поиска ведущего столбца.
// ----------------------------------------------------------------------------
static int gf2_rank64(const uint64_t rows[64]) noexcept {
    uint64_t basis[64] = { 0 };
    int rank = 0;
    for (int i = 0; i < 64; ++i) {
        uint64_t x = rows[i];
        while (x != 0) {
            int p = std::countr_zero(x);
            if (basis[p] != 0) {
                x ^= basis[p];
            }
            else {
                basis[p] = x;
                ++rank;
                break;
            }
        }
    }
    return rank;
}

// ----------------------------------------------------------------------------
// Точные теоретические вероятности ранга случайной матрицы 64x64 над F_2
// ----------------------------------------------------------------------------
// Пусть d = 64 - r — дефект ранга (d >= 0). Для квадратной матрицы n x n (n=64):
//   P(R = 64 - d) = 2^(-d^2) * [ prod_{k=d+1}^{64} (1 - 2^-k) ]
//                            / [ prod_{k=1}^{d}    (1 - 2^-k) ]
// ----------------------------------------------------------------------------
static double gf2_rank64_exact_prob(int d) noexcept {
    if (d < 0 || d > 64) return 0.0;
    double num = 1.0;
    for (int k = d + 1; k <= 64; ++k) {
        num *= (1.0 - std::ldexp(1.0, -k));
    }
    double den = 1.0;
    for (int k = 1; k <= d; ++k) {
        den *= (1.0 - std::ldexp(1.0, -k));
    }
    return std::ldexp(num / den, -d * d);
}

static std::array<double, 4> compute_gf2_rank64_probs() noexcept {
    const double p64 = gf2_rank64_exact_prob(0);
    const double p63 = gf2_rank64_exact_prob(1);
    const double p62 = gf2_rank64_exact_prob(2);
    const double p_le61 = std::max(0.0, 1.0 - (p64 + p63 + p62));
    return { p64, p63, p62, p_le61 };
}

// Вычисление E[R] через матожидание дефекта d = 64 - R для избежания потери
// точности при вычитании близких чисел: E[R] = 64 - E[d].
static double compute_gf2_rank64_expected() noexcept {
    double e_defect = 0.0;
    for (int d = 1; d <= 10; ++d) {
        e_defect += static_cast<double>(d) * gf2_rank64_exact_prob(d);
    }
    return 64.0 - e_defect;
}

// Вычисление Var[R] = Var[64 - R] = Var[d] = E[d^2] - (E[d])^2.
// Это гарантирует полную численную устойчивость в double без вычитания ~63.15^2.
static double compute_gf2_rank64_variance() noexcept {
    double e_d1 = 0.0;
    double e_d2 = 0.0;
    for (int d = 1; d <= 10; ++d) {
        const double p = gf2_rank64_exact_prob(d);
        const double dd = static_cast<double>(d);
        e_d1 += dd * p;
        e_d2 += (dd * dd) * p;
    }
    return std::max(0.0, e_d2 - e_d1 * e_d1);
}

static bool selftest_math_and_api() noexcept {
    // 1. Проверка линейной алгебры над F_2
    uint64_t mat_id[64];
    uint64_t mat_zero[64];
    uint64_t mat_dep[64];
    for (int i = 0; i < 64; ++i) {
        mat_id[i] = (1ULL << i);
        mat_zero[i] = 0ULL;
        mat_dep[i] = (i < 63) ? (1ULL << i) : ((1ULL << 0) ^ (1ULL << 1));
    }
    if (gf2_rank64(mat_id) != 64) return false;
    if (gf2_rank64(mat_zero) != 0)  return false;
    if (gf2_rank64(mat_dep) != 63) return false;

    // 2. Проверка констант распределения ранга над F_2
    const auto probs = compute_gf2_rank64_probs();
    if (std::fabs(probs[0] - 0.2887880950866024) > 1e-9) return false;
    if (std::fabs(probs[1] - 0.5775761901732048) > 1e-9) return false;
    if (std::fabs(probs[2] - 0.1283502644829344) > 1e-9) return false;
    if (std::fabs(probs[3] - 0.0052854502572583) > 1e-9) return false;

    const double exp_r = compute_gf2_rank64_expected();
    const double var_r = compute_gf2_rank64_variance();
    if (std::fabs(exp_r - 63.14982017) > 1e-6) return false;
    if (std::fabs(var_r - 0.41606808) > 1e-6) return false;

    // 3. Проверка эквивалентности безопасных оберток cldiff* и ядер cldiff*_fast
    {
        uint64_t p1 = 123, g1 = 456, p2 = 123, g2 = 456;
        if (cldiff(&p1, &g1) != cldiff_fast(&p2, &g2)) return false;
        if (p1 != p2 || g1 != g2) return false;
    }
    {
        uint64_t p1 = 1, g1 = 2, w1 = 3, x1 = 4;
        uint64_t p2 = 1, g2 = 2, w2 = 3, x2 = 4;
        alignas(64) uint64_t b1[CLDIFF_H_V2_BLOCK_SIZE];
        alignas(64) uint64_t b2[CLDIFF_H_V2_BLOCK_SIZE];
        cldiffv2(&p1, &g1, &w1, &x1, b1);
        cldiffv2_fast(&p2, &g2, &w2, &x2, b2);
        if (std::memcmp(b1, b2, sizeof(b1)) != 0) return false;
    }
    {
        uint64_t p1 = 10, g1 = 20, w1 = 30, x1 = 40;
        uint64_t p2 = 10, g2 = 20, w2 = 30, x2 = 40;
        if (cldiffv3(&p1, &g1, &w1, &x1) != cldiffv3_fast(&p2, &g2, &w2, &x2)) return false;
        if (p1 != p2 || g1 != g2 || w1 != w2 || x1 != x2) return false;
    }
    return true;
}

// ============================================================================
// РАЗДЕЛ 1. Т-функция Климова–Шамира и топология косого произведения
// ============================================================================
// Вспомогательный шаг для проверки координаты p на полных 64-битных словах
static uint64_t advance_p_64(int gen_id, uint64_t p, uint64_t g, uint64_t w, uint64_t x) noexcept {
    alignas(64) uint64_t blk[CLDIFF_H_V2_BLOCK_SIZE];
    if (gen_id == 1)      (void)cldiff_fast(&p, &g);
    else if (gen_id == 2) cldiffv2_fast(&p, &g, &w, &x, blk);
    else                  (void)cldiffv3_fast(&p, &g, &w, &x);
    return p;
}

static Verdict run_section1_topology() {
    std::cout << "================================================================================\n";
    std::cout << " РАЗДЕЛ 1: Т-ФУНКЦИЯ КЛИМОВА-ШАМИРА И ТОПОЛОГИЯ КОСОГО ПРОИЗВЕДЕНИЯ\n";
    std::cout << "================================================================================\n";

    Verdict sec_verdict = Verdict::OK;

    // ------------------------------------------------------------------------
    // 1A. Проверка критерия Климова–Шамира на Z / 2^16 Z для p <- p + (p^2 | C)
    // ------------------------------------------------------------------------
    // Так как p^2 mod 8 in {0, 1, 4}, бит 1 у квадрата всегда равен 0.
    // По теореме Климова–Шамира (CHES 2002) отображение p -> p + (p^2 | C) mod 2^w
    // образует единый цикл полной длины 2^w тогда и только тогда, когда в младших
    // разрядах одновременно установлены бит 0 и бит 2: (C & 5) == 5.
    // На множестве C in {0..7} это выполняется при C = 5 (101_2, минимальный вес
    // Хэмминга, выбранный в cldiff.h) и C = 7 (111_2).
    // ------------------------------------------------------------------------
    std::cout << "  [1A] Базовый шаг p <- p + (p^2 | C) mod 2^16 (критерий Климова-Шамира):\n       ";
    bool tfunc_criteria_ok = true;
    for (uint16_t c = 0; c <= 7; ++c) {
        uint16_t p = 0;
        uint32_t steps = 0;
        std::vector<uint8_t> visited(65536, 0);
        while (!visited[p]) {
            visited[p] = 1;
            const uint16_t p_sq = static_cast<uint16_t>(
                (static_cast<uint32_t>(p) * static_cast<uint32_t>(p)) & 0xFFFFu);
            p = static_cast<uint16_t>(p + (p_sq | c));
            ++steps;
        }
        const bool is_full = (steps == 65536 && p == 0);
        const bool expected_full = ((c & 5u) == 5u);
        if (is_full != expected_full) tfunc_criteria_ok = false;

        std::cout << "C=" << c << ":" << steps << (is_full ? "[FULL] " : " ");
    }
    Verdict v_1a = tfunc_criteria_ok ? Verdict::OK : Verdict::FAIL;
    sec_verdict = merge_verdict(sec_verdict, v_1a);
    std::cout << "-> " << verdict_str(v_1a) << "\n\n";

    // ------------------------------------------------------------------------
    // 1B-a. Проверка автономности координаты p на 64 битах и на 8-битной редукции
    // ------------------------------------------------------------------------
    // Фиксируем p и независимо варьируем каждое из остальных слов состояния
    // (g, w, x по отдельности). Доля испытаний, в которых изменилось выходное
    // значение p', измеряет прямую зависимость p' от соответствующего слова:
    //   - В v1: p_{n+1} зависит только от p_n => dep(g) == 0.0.
    //     Это означает, что каждый цикл состояний (p, g) имеет длину, КРАТНУЮ 2^w,
    //     но для forward secrecy это структурное предупреждение [WARN], так как
    //     координата p однозначно обращается подъёмом Гензеля.
    //   - В v2 и v3: p обновляется с участием остальных слов => сцепление обязательно,
    //     автономность p здесь являлась бы ошибкой [FAIL].
    // ------------------------------------------------------------------------
    constexpr int DEP_TRIALS_64 = 4096;
    auto measure_p_dep_64 = [](int gen_id, int word_to_vary) noexcept -> double {
        uint64_t seed = 0x243F6A8885A308D3ULL ^ (static_cast<uint64_t>(gen_id) << 32)
            ^ static_cast<uint64_t>(word_to_vary);
        int changed = 0;
        for (int t = 0; t < DEP_TRIALS_64; ++t) {
            const uint64_t p0 = splitmix64(seed);
            const uint64_t g0 = splitmix64(seed);
            const uint64_t w0 = splitmix64(seed);
            const uint64_t x0 = splitmix64(seed);
            const uint64_t delta = splitmix64(seed) | 1ULL; // Гарантированно ненулевое возмущение

            const uint64_t p_ref = advance_p_64(gen_id, p0, g0, w0, x0);
            uint64_t g1 = g0, w1 = w0, x1 = x0;
            if (word_to_vary == 1)      g1 ^= delta;
            else if (word_to_vary == 2) w1 ^= delta;
            else                        x1 ^= delta;

            const uint64_t p_alt = advance_p_64(gen_id, p0, g1, w1, x1);
            if (p_alt != p_ref) ++changed;
        }
        return static_cast<double>(changed) / static_cast<double>(DEP_TRIALS_64);
        };

    const double v1_dep64_g = measure_p_dep_64(1, 1);
    const double v2_dep64_g = measure_p_dep_64(2, 1);
    const double v2_dep64_w = measure_p_dep_64(2, 2);
    const double v2_dep64_x = measure_p_dep_64(2, 3);
    const double v3_dep64_g = measure_p_dep_64(3, 1);
    const double v3_dep64_w = measure_p_dep_64(3, 2);
    const double v3_dep64_x = measure_p_dep_64(3, 3);

    // Дополнительно проверяем 8-битную редукцию с независимым варьированием g, w, x
    bool v1_p_auto_8bit = true;
    for (uint32_t p0 = 0; p0 < 256 && v1_p_auto_8bit; ++p0) {
        uint8_t p_ref = static_cast<uint8_t>(p0), g_ref = 0;
        (void)cldiff_fast<uint8_t>(&p_ref, &g_ref);
        for (uint32_t g0 = 1; g0 < 256; ++g0) {
            uint8_t p = static_cast<uint8_t>(p0), g = static_cast<uint8_t>(g0);
            (void)cldiff_fast<uint8_t>(&p, &g);
            if (p != p_ref) { v1_p_auto_8bit = false; break; }
        }
    }

    // Вердикты по 1B-a:
    // - v1: автономность p (dep_g == 0) является ожидаемым свойством архитектуры v1,
    //       но получает статус WARN из-за обратимости p по Гензелю (forward secrecy).
    // - v2, v3: все три слова (g, w, x) должны нетривиально влиять на p' (> 99.9% на 64 битах).
    const Verdict v_1b_v1 = (v1_dep64_g == 0.0 && v1_p_auto_8bit) ? Verdict::WARN : Verdict::FAIL;
    const Verdict v_1b_v2 = (v2_dep64_g > 0.999 && v2_dep64_w > 0.999 && v2_dep64_x > 0.999)
        ? Verdict::OK : Verdict::FAIL;
    const Verdict v_1b_v3 = (v3_dep64_g > 0.999 && v3_dep64_w > 0.999 && v3_dep64_x > 0.999)
        ? Verdict::OK : Verdict::FAIL;

    sec_verdict = merge_verdict(sec_verdict, v_1b_v1);
    sec_verdict = merge_verdict(sec_verdict, v_1b_v2);
    sec_verdict = merge_verdict(sec_verdict, v_1b_v3);

    std::cout << "  [1B-a] Проверка автономности координаты p на 64 битах (N=" << DEP_TRIALS_64
        << " испытаний на слово):\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "         v1<uint64_t>: dep(p'|g)=" << (v1_dep64_g * 100.0) << "% (8-бит: "
        << (v1_p_auto_8bit ? "0.00%" : ">0%") << ")"
        << " -> координата p автономна (длина каждого цикла кратна 2^w,\n"
        << "                       но p обратима подъёмом Гензеля) -> "
        << verdict_str(v_1b_v1) << "\n";
    std::cout << "         v2<uint64_t>: dep(p'|g)=" << (v2_dep64_g * 100.0)
        << "% | dep(p'|w)=" << (v2_dep64_w * 100.0)
        << "% | dep(p'|x)=" << (v2_dep64_x * 100.0)
        << "% -> p нелинейно сцеплена со всеми словами -> "
        << verdict_str(v_1b_v2) << "\n";
    std::cout << "         v3<uint64_t>: dep(p'|g)=" << (v3_dep64_g * 100.0)
        << "% | dep(p'|w)=" << (v3_dep64_w * 100.0)
        << "% | dep(p'|x)=" << (v3_dep64_x * 100.0)
        << "% -> p нелинейно сцеплена со всеми словами -> "
        << verdict_str(v_1b_v3) << "\n\n";

    // ------------------------------------------------------------------------
    // 1B-b. Полная декомпозиция функционального графа cldiff_fast<uint8_t>
    //       за O(N) алгоритмом Кана (Kahn's Peeling Algorithm)
    // ------------------------------------------------------------------------
    constexpr uint32_t N_STATES = 65536;
    std::vector<uint32_t> next_state(N_STATES, 0);
    std::vector<uint32_t> in_degree(N_STATES, 0);

    for (uint32_t s = 0; s < N_STATES; ++s) {
        uint8_t p = static_cast<uint8_t>(s & 0xFFu);
        uint8_t g = static_cast<uint8_t>((s >> 8) & 0xFFu);
        (void)cldiff_fast<uint8_t>(&p, &g);
        const uint32_t ns = static_cast<uint32_t>(p) | (static_cast<uint32_t>(g) << 8);
        next_state[s] = ns;
        in_degree[ns]++;
    }

    uint32_t deg0_count = 0;
    uint32_t deg1_count = 0;
    uint32_t deg_multi_count = 0;
    uint32_t max_in_deg = 0;

    std::vector<uint32_t> queue;
    queue.reserve(N_STATES);
    std::vector<uint32_t> deg_work = in_degree;

    for (uint32_t s = 0; s < N_STATES; ++s) {
        const uint32_t d = in_degree[s];
        if (d == 0) {
            ++deg0_count;
            queue.push_back(s);
        }
        else if (d == 1) {
            ++deg1_count;
        }
        else {
            ++deg_multi_count;
        }
        if (d > max_in_deg) max_in_deg = d;
    }

    std::vector<uint32_t> max_tree_depth(N_STATES, 0);
    size_t head = 0;
    while (head < queue.size()) {
        const uint32_t u = queue[head++];
        const uint32_t v = next_state[u];
        if (max_tree_depth[u] + 1 > max_tree_depth[v]) {
            max_tree_depth[v] = max_tree_depth[u] + 1;
        }
        if (--deg_work[v] == 0) {
            queue.push_back(v);
        }
    }

    std::vector<uint8_t> cycle_visited(N_STATES, 0);
    std::vector<uint32_t> cycle_lengths;
    uint32_t total_cycle_nodes = 0;
    uint32_t global_max_tail = 0;

    for (uint32_t s = 0; s < N_STATES; ++s) {
        if (max_tree_depth[s] > global_max_tail) {
            global_max_tail = max_tree_depth[s];
        }
        if (deg_work[s] > 0 && !cycle_visited[s]) {
            uint32_t len = 0;
            uint32_t curr = s;
            while (!cycle_visited[curr]) {
                cycle_visited[curr] = 1;
                curr = next_state[curr];
                ++len;
            }
            cycle_lengths.push_back(len);
            total_cycle_nodes += len;
        }
    }
    std::sort(cycle_lengths.begin(), cycle_lengths.end(), std::greater<uint32_t>());

    std::vector<int32_t> step_seen(N_STATES, -1);
    uint32_t cur0 = 0;
    int32_t step0 = 0;
    while (step_seen[cur0] == -1) {
        step_seen[cur0] = step0++;
        cur0 = next_state[cur0];
    }
    const uint32_t zero_tail_len = static_cast<uint32_t>(step_seen[cur0]);
    const uint32_t zero_cycle_len = static_cast<uint32_t>(step0 - step_seen[cur0]);

    const double goe_pct = 100.0 * static_cast<double>(deg0_count) / static_cast<double>(N_STATES);
    const double d1_pct = 100.0 * static_cast<double>(deg1_count) / static_cast<double>(N_STATES);

    const double flajolet_expected_cycle_nodes = std::sqrt(3.14159265358979323846 * N_STATES / 2.0);
    const double flajolet_expected_cycles = 0.5 * std::log(static_cast<double>(N_STATES));

    // Проверяем, что длина каждого цикла состояний в 8-битной редукции v1 кратна 2^8 = 256,
    // а доля Garden-of-Eden лежит в окрестности 1/e (~36.79%).
    bool all_cycles_mult_256 = !cycle_lengths.empty();
    for (uint32_t len : cycle_lengths) {
        if (len == 0 || (len % 256u) != 0u) all_cycles_mult_256 = false;
    }
    const bool graph_ok = all_cycles_mult_256 && (goe_pct >= 34.0) && (goe_pct <= 40.0);
    const Verdict v_1b_graph = graph_ok ? Verdict::OK : Verdict::FAIL;
    sec_verdict = merge_verdict(sec_verdict, v_1b_graph);

    std::cout << "  [1B-b] Декомпозиция функционального графа cldiff_fast<uint8_t> (2^16 = 65536 состояний):\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "         Распределение полустепеней захода (прообразов состояния):\n";
    std::cout << "           d=0 (Garden-of-Eden): " << deg0_count << " (" << goe_pct
        << "%, эталон 1/e = 36.79%) | d=1: " << deg1_count << " (" << d1_pct
        << "%) | d>=2: " << deg_multi_count << " (max d=" << max_in_deg << ")\n";
    std::cout << "         Аттракторы: циклов = " << cycle_lengths.size()
        << " | вершин на циклах = " << total_cycle_nodes
        << " | макс. глубина дерева подхода = " << global_max_tail << "\n";
    std::cout << "         [INFO: справочное сравнение со случайным отображением Флажоле-Одлижко, не критерий]:\n";
    std::cout << "           ожид. вершин на циклах ~ " << std::setprecision(1) << flajolet_expected_cycle_nodes
        << ", ожид. число циклов ~ " << flajolet_expected_cycles << "\n";
    std::cout << "         Длины циклов (кратны 2^8 = 256): ";
    for (size_t i = 0; i < cycle_lengths.size(); ++i) {
        std::cout << cycle_lengths[i] << (i + 1 < cycle_lengths.size() ? ", " : "");
    }
    std::cout << "\n         Траектория из (0, 0): цикл = " << zero_cycle_len
        << ", предпериод (хвост) = " << zero_tail_len
        << " -> " << verdict_str(v_1b_graph) << "\n\n";

    return sec_verdict;
}

// ============================================================================
// РАЗДЕЛ 2. Истинный тест ранга бинарных матриц (64x64) над F_2
// ============================================================================
enum class MatrixMode : int {
    Full64 = 0, // 64 последовательных 64-битных слова (стандарт NIST SP 800-22 / Marsaglia)
    LowBytePack = 1, // Упаковка по 8 последовательных младших байтов (512 выходов на матрицу)
    Bit0_LSB = 2, // Изолированный бит 0 (LSB): 64x64 = 4096 выходов на матрицу
    Bit1 = 3, // Изолированный бит 1:       64x64 = 4096 выходов на матрицу
    Bit63_MSB = 4  // Изолированный бит 63 (MSB): 64x64 = 4096 выходов на матрицу
};

struct StreamState {
    int gen_id;
    uint64_t p, g, w, x;
    alignas(64) uint64_t v2_buf[CLDIFF_H_V2_BLOCK_SIZE];
    size_t v2_idx;

    void init(int id, uint64_t seed) noexcept {
        gen_id = id;
        p = splitmix64(seed);
        g = splitmix64(seed);
        w = splitmix64(seed);
        x = splitmix64(seed);
        v2_idx = CLDIFF_H_V2_BLOCK_SIZE;
    }

    inline uint64_t next() noexcept {
        if (gen_id == 1) {
            return cldiff_fast(&p, &g);
        }
        else if (gen_id == 2) {
            if (v2_idx >= CLDIFF_H_V2_BLOCK_SIZE) {
                cldiffv2_fast(&p, &g, &w, &x, v2_buf);
                v2_idx = 0;
            }
            return v2_buf[v2_idx++];
        }
        else {
            return cldiffv3_fast(&p, &g, &w, &x);
        }
    }
};

static inline void build_stream_matrix(StreamState& st, MatrixMode mode, uint64_t mat[64]) noexcept {
    if (mode == MatrixMode::Full64) {
        for (int r = 0; r < 64; ++r) {
            mat[r] = st.next();
        }
    }
    else if (mode == MatrixMode::LowBytePack) {
        for (int r = 0; r < 64; ++r) {
            uint64_t row = 0;
            for (int b = 0; b < 8; ++b) {
                row |= (st.next() & 0xFFULL) << (b * 8);
            }
            mat[r] = row;
        }
    }
    else {
        const int bit_shift = (mode == MatrixMode::Bit0_LSB) ? 0
            : (mode == MatrixMode::Bit1) ? 1 : 63;
        for (int r = 0; r < 64; ++r) {
            uint64_t row = 0;
            for (int b = 0; b < 64; ++b) {
                row |= ((st.next() >> bit_shift) & 1ULL) << b;
            }
            mat[r] = row;
        }
    }
}

// Побитово-воспроизводимый между системами с разным числом ядер тест ранга
// за счёт разбиения N_MATRICES на фиксированное число (NUM_STREAMS = 64)
// независимых детерминированных подпотоков.
static Verdict test_stream_matrix_rank(int gen_id, const char* name, MatrixMode mode,
    int n_matrices, double alpha_threshold) {
    const auto probs = compute_gf2_rank64_probs();
    uint64_t c64 = 0, c63 = 0, c62 = 0, c61 = 0;

    constexpr int NUM_STREAMS = 64;
    const int base_chunk = n_matrices / NUM_STREAMS;
    const int rem_chunk = n_matrices % NUM_STREAMS;

#pragma omp parallel for schedule(static, 1) reduction(+:c64, c63, c62, c61)
    for (int s = 0; s < NUM_STREAMS; ++s) {
        const int my_count = base_chunk + (s < rem_chunk ? 1 : 0);
        StreamState st;
        const uint64_t seed = 0x7F4A7C159E3779B9ULL
            ^ (static_cast<uint64_t>(gen_id) * 0x100000001B3ULL)
            ^ (static_cast<uint64_t>(mode) * 0x9E3779B97F4A7C15ULL)
            ^ static_cast<uint64_t>(s);
        st.init(gen_id, seed);

        uint64_t mat[64];
        for (int m = 0; m < my_count; ++m) {
            build_stream_matrix(st, mode, mat);
            const int r = gf2_rank64(mat);
            if (r == 64)      ++c64;
            else if (r == 63) ++c63;
            else if (r == 62) ++c62;
            else              ++c61;
        }
    }

    const uint64_t obs[4] = { c64, c63, c62, c61 };
    double chi2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double exp_i = static_cast<double>(n_matrices) * probs[i];
        const double diff = static_cast<double>(obs[i]) - exp_i;
        chi2 += (diff * diff) / exp_i;
    }
    const double p_val = chi2_p_value(chi2, 3);
    const Verdict v = (p_val >= alpha_threshold) ? Verdict::OK : Verdict::FAIL;

    std::cout << "  " << std::left << std::setw(26) << name << std::right
        << " | R64:" << std::setw(6) << c64
        << " R63:" << std::setw(6) << c63
        << " R62:" << std::setw(5) << c62
        << " R<=61:" << std::setw(4) << c61
        << " | chi2=" << std::fixed << std::setprecision(2) << std::setw(6) << chi2
        << " | p=" << std::setprecision(4) << std::setw(6) << p_val
        << " | " << verdict_str(v) << "\n";
    return v;
}

static Verdict test_zero_seed_matrix_rank(int gen_id, const char* name) {
    constexpr int N_MATS = 256;
    const double exp_r = compute_gf2_rank64_expected();
    const double std_r = std::sqrt(compute_gf2_rank64_variance());

    StreamState st;
    st.gen_id = gen_id;
    st.p = 0; st.g = 0; st.w = 0; st.x = 0;
    st.v2_idx = CLDIFF_H_V2_BLOCK_SIZE;

    uint64_t mat[64];
    build_stream_matrix(st, MatrixMode::Full64, mat);
    const int first_rank = gf2_rank64(mat);

    double sum_ranks = static_cast<double>(first_rank);
    for (int m = 1; m < N_MATS; ++m) {
        build_stream_matrix(st, MatrixMode::Full64, mat);
        sum_ranks += static_cast<double>(gf2_rank64(mat));
    }
    const double mean_r = sum_ranks / static_cast<double>(N_MATS);
    const double z_score = (mean_r - exp_r) / (std_r / std::sqrt(static_cast<double>(N_MATS)));
    const Verdict v = (first_rank >= 61 && std::fabs(z_score) <= 4.5) ? Verdict::OK : Verdict::FAIL;

    std::cout << "  " << std::left << std::setw(26) << name << std::right
        << " | R(mat#1)=" << std::setw(2) << first_rank
        << " | Mean(256)=" << std::fixed << std::setprecision(4) << mean_r
        << " (ожид. " << exp_r << ")"
        << " | Z=" << std::showpos << std::setprecision(2) << std::setw(6) << z_score << std::noshowpos
        << " (порог |Z|<=4.50, без поправки на 3 ген.) | " << verdict_str(v) << "\n";
    return v;
}

static Verdict run_section2_matrix_rank() {
    constexpr int N_FULL_MATRICES = 100000;
    constexpr int N_BIT_MATRICES = 10000;
    constexpr int NUM_TESTS_SEC2 = 15;
    const double alpha_bonf = 0.001 / static_cast<double>(NUM_TESTS_SEC2);

    std::cout << "================================================================================\n";
    std::cout << " РАЗДЕЛ 2: РАНГ БИНАРНЫХ МАТРИЦ 64x64 НАД ПОЛЕМ ГАЛУА F_2\n";
    std::cout << "================================================================================\n";
    std::cout << "  Порог с поправкой Бонферрони на " << NUM_TESTS_SEC2 << " потоковых тестов: alpha = "
        << std::scientific << std::setprecision(2) << alpha_bonf << std::fixed << "\n\n";

    Verdict sec_verdict = Verdict::OK;

    std::cout << "  [2A] Прямая матрица 64x64 (Full64, N = " << N_FULL_MATRICES << " матриц):\n";
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(1, "cldiff_v1 (Full64)", MatrixMode::Full64, N_FULL_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(2, "cldiff_v2 (Full64)", MatrixMode::Full64, N_FULL_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(3, "cldiff_v3 (Full64)", MatrixMode::Full64, N_FULL_MATRICES, alpha_bonf));

    std::cout << "\n  [2B] Упакованные младшие байты (LowBytePack, N = " << N_FULL_MATRICES << " матриц):\n";
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(1, "cldiff_v1 (LowBytePack)", MatrixMode::LowBytePack, N_FULL_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(2, "cldiff_v2 (LowBytePack)", MatrixMode::LowBytePack, N_FULL_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(3, "cldiff_v3 (LowBytePack)", MatrixMode::LowBytePack, N_FULL_MATRICES, alpha_bonf));

    std::cout << "\n  [2C] Изолированный младший бит (Bit 0 / LSB, N = " << N_BIT_MATRICES << " матриц):\n";
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(1, "cldiff_v1 (Bit 0 LSB)", MatrixMode::Bit0_LSB, N_BIT_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(2, "cldiff_v2 (Bit 0 LSB)", MatrixMode::Bit0_LSB, N_BIT_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(3, "cldiff_v3 (Bit 0 LSB)", MatrixMode::Bit0_LSB, N_BIT_MATRICES, alpha_bonf));

    std::cout << "\n  [2D] Изолированный бит 1 (Bit 1, N = " << N_BIT_MATRICES << " матриц):\n";
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(1, "cldiff_v1 (Bit 1)", MatrixMode::Bit1, N_BIT_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(2, "cldiff_v2 (Bit 1)", MatrixMode::Bit1, N_BIT_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(3, "cldiff_v3 (Bit 1)", MatrixMode::Bit1, N_BIT_MATRICES, alpha_bonf));

    std::cout << "\n  [2E] Изолированный старший бит (Bit 63 / MSB, N = " << N_BIT_MATRICES << " матриц):\n";
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(1, "cldiff_v1 (Bit 63 MSB)", MatrixMode::Bit63_MSB, N_BIT_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(2, "cldiff_v2 (Bit 63 MSB)", MatrixMode::Bit63_MSB, N_BIT_MATRICES, alpha_bonf));
    sec_verdict = merge_verdict(sec_verdict, test_stream_matrix_rank(3, "cldiff_v3 (Bit 63 MSB)", MatrixMode::Bit63_MSB, N_BIT_MATRICES, alpha_bonf));

    std::cout << "\n  [2F] Выход из нулевого состояния (Zero-Seed p=g=w=x=0, первые 256 матриц):\n";
    sec_verdict = merge_verdict(sec_verdict, test_zero_seed_matrix_rank(1, "cldiff_v1 (Zero-Seed)"));
    sec_verdict = merge_verdict(sec_verdict, test_zero_seed_matrix_rank(2, "cldiff_v2 (Zero-Seed)"));
    sec_verdict = merge_verdict(sec_verdict, test_zero_seed_matrix_rank(3, "cldiff_v3 (Zero-Seed)"));
    std::cout << "\n";

    return sec_verdict;
}

// ============================================================================
// РАЗДЕЛ 3. Ранг и треугольность дискретного Якобиана (производных первого порядка)
// ============================================================================
// Аналитическое обоснование:
//   Для чистого T-шага f(x) = x + (x^2 | c) с нечётным c и переворота бита i
//   (x' = x ^ 2^i, т.е. x' - x = +-2^i):
//     - При i >= 1: x'^2 - x^2 = (x' - x)(x' + x) делится на 2^(i+1), поэтому
//       x'^2 | c и x^2 | c полностью совпадают в младших битах 0..i.
//     - При i = 0: бит 0 у x^2 | c всегда равен 1 (так как c нечётно), поэтому
//       он не меняется.
//   Следовательно, вектор производной Delta_i = f(x') ^ f(x) имеет младший
//   установленный бит ровно в позиции i: ctz(Delta_i) == i для всех i in {0..63}.
//   Матрица Delta_0..Delta_63 является строго унитреугольной при ЛЮБОМ x:
//     - Ранг равен 64 в 100% испытаний (тогда как для случайной матрицы над F_2
//       доля R=64 составляет 28.88%).
//     - Статистика Z = (64 - 63.14982017) / (0.64503339 / sqrt(2500)) = +65.899sigma
//       является детерминированной константой.
//   Чтобы строго отличить 2-адическую треугольность (при которой младшие биты
//   выхода зависят только от младших битов входа, открывая поэтапную атаку) от
//   общей аффинной биекции (у которой тоже R === 64), мы дополнительно измеряем:
//     1) Долю матриц с полным рангом R=64 (ожидание для случайной матрицы: 28.88%).
//     2) Долю унитреугольных матриц Triang% (проверка forall i: ctz(Delta_i) == i).
// ============================================================================
static uint64_t eval_generator_depth(int gen_id, int depth,
    uint64_t p, uint64_t g, uint64_t w, uint64_t x) noexcept {
    if (gen_id == 0) {
        // Контрольная чистая 2-адическая T-функция без сдвигов вправо
        for (int d = 0; d < depth; ++d) {
            p = p + ((p * p) | 5ULL);
            g = g + ((g * g) | 5ULL) + (p << 1);
        }
        return p ^ g;
    }
    else if (gen_id == 1) {
        uint64_t out = 0;
        for (int d = 0; d < depth; ++d) out = cldiff_fast(&p, &g);
        return out;
    }
    else if (gen_id == 2) {
        alignas(64) uint64_t blk[CLDIFF_H_V2_BLOCK_SIZE];
        for (int d = 0; d < depth; ++d) cldiffv2_fast(&p, &g, &w, &x, blk);
        return blk[0];
    }
    else {
        uint64_t out = 0;
        for (int d = 0; d < depth; ++d) out = cldiffv3_fast(&p, &g, &w, &x);
        return out;
    }
}

struct JacobianResult {
    double mean_rank;
    double z_score;
    double r64_pct;
    double triang_pct;
    Verdict verdict;
};

static JacobianResult test_jacobian_rank_subtest(int gen_id, int word_idx, int depth,
    const char* label, int n_trials,
    double z_crit, bool is_control) {
    const double exp_r = compute_gf2_rank64_expected();
    const double std_r = std::sqrt(compute_gf2_rank64_variance());

    double sum_ranks = 0.0;
    int min_r = 64;
    int max_r = 0;
    int count_r64 = 0;
    int count_triang = 0;

    const uint64_t subtest_seed = 0x517CC1B727220A95ULL
        ^ (static_cast<uint64_t>(gen_id) << 48)
        ^ (static_cast<uint64_t>(word_idx) << 32)
        ^ (static_cast<uint64_t>(depth) << 16);

#pragma omp parallel for schedule(static) reduction(+:sum_ranks, count_r64, count_triang) \
                                              reduction(min:min_r) reduction(max:max_r)
    for (int t = 0; t < n_trials; ++t) {
        // Неперекрывающаяся инициализация по индексу испытания t
        uint64_t st = subtest_seed + static_cast<uint64_t>(t);
        uint64_t rng = splitmix64(st);
        const uint64_t p0 = splitmix64(rng);
        const uint64_t g0 = splitmix64(rng);
        const uint64_t w0 = splitmix64(rng);
        const uint64_t x0 = splitmix64(rng);

        const uint64_t base_out = eval_generator_depth(gen_id, depth, p0, g0, w0, x0);

        uint64_t jac_rows[64];
        bool is_unit_triangular = true;
        for (int b = 0; b < 64; ++b) {
            const uint64_t mask = (1ULL << b);
            const uint64_t p = (word_idx == 0) ? (p0 ^ mask) : p0;
            const uint64_t g = (word_idx == 1) ? (g0 ^ mask) : g0;
            const uint64_t w = (word_idx == 2) ? (w0 ^ mask) : w0;
            const uint64_t x = (word_idx == 3) ? (x0 ^ mask) : x0;
            const uint64_t delta = base_out ^ eval_generator_depth(gen_id, depth, p, g, w, x);
            jac_rows[b] = delta;
            if (delta == 0ULL || std::countr_zero(delta) != b) {
                is_unit_triangular = false;
            }
        }
        const int r = gf2_rank64(jac_rows);
        sum_ranks += static_cast<double>(r);
        if (r == 64) ++count_r64;
        if (is_unit_triangular) ++count_triang;
        if (r < min_r) min_r = r;
        if (r > max_r) max_r = r;
    }

    const double mean_r = sum_ranks / static_cast<double>(n_trials);
    const double se_r = std_r / std::sqrt(static_cast<double>(n_trials));
    const double z_score = (mean_r - exp_r) / se_r;
    const double r64_pct = 100.0 * static_cast<double>(count_r64) / static_cast<double>(n_trials);
    const double triang_pct = 100.0 * static_cast<double>(count_triang) / static_cast<double>(n_trials);

    Verdict v = Verdict::OK;
    if (is_control) {
        // Для контрольной 2-адической T-функции ранг обязан быть тождественно 64 (100%)
        // и матрица обязана быть унитреугольной в 100% испытаний.
        v = (count_r64 == n_trials && count_triang == n_trials) ? Verdict::OK : Verdict::FAIL;
    }
    else {
        // Для генераторов cldiff вердикт FAIL означает обнаружение алгебраической
        // структуры (треугольности, биективного вырождения или потери ранга).
        const bool mean_ok = (std::fabs(z_score) <= z_crit) && (min_r >= 58);
        const bool triang_ok = (count_triang == 0);
        v = (mean_ok && triang_ok) ? Verdict::OK : Verdict::FAIL;
    }

    std::cout << "  " << std::left << std::setw(28) << label << std::right
        << " | Mean=" << std::fixed << std::setprecision(3) << std::setw(6) << mean_r
        << " [" << std::setw(2) << min_r << ".." << std::setw(2) << max_r << "]"
        << " | R=64:" << std::setprecision(1) << std::setw(5) << r64_pct << "%"
        << " | Triang:" << std::setw(5) << triang_pct << "%"
        << " | Z=" << std::showpos << std::setprecision(2) << std::setw(6) << z_score << std::noshowpos
        << " | " << (is_control ? (v == Verdict::OK ? "[DETECTED/OK]" : "[FAIL]") : verdict_str(v))
        << "\n";

    return { mean_r, z_score, r64_pct, triang_pct, v };
}

static Verdict run_section3_jacobian_rank() {
    constexpr int N_JACOBIAN_TRIALS = 2500;
    // 20 подтестов cldiff -> двусторонний порог с поправкой Бонферрони при alpha = 0.001:
    // p_single = 0.001 / 20 = 0.00005 -> Z_crit = 4.06
    constexpr int NUM_SUBTESTS = 20;
    constexpr double Z_CRIT = 4.06;

    const double exp_r = compute_gf2_rank64_expected();
    const double probs64 = compute_gf2_rank64_probs()[0] * 100.0;

    std::cout << "================================================================================\n";
    std::cout << " РАЗДЕЛ 3: РАНГ И ТРЕУГОЛЬНОСТЬ ДИСКРЕТНОГО ЯКОБИАНА (N = " << N_JACOBIAN_TRIALS << " ИСПЫТАНИЙ)\n";
    std::cout << "================================================================================\n";
    std::cout << "  Эталон случайной матрицы F_2: Mean = " << std::fixed << std::setprecision(4) << exp_r
        << " | R=64 = " << std::setprecision(2) << probs64 << "% | Triang = 0.0%\n";
    std::cout << "  Эталон 2-адической T-функции: Mean = 64.0000 | R=64 = 100.0% | Triang = 100.0% (Z = +65.90)\n";
    std::cout << "  Для cldiff вердикт [FAIL] означает обнаружение алгебраической структуры (|Z| > "
        << Z_CRIT << ").\n\n";

    Verdict sec_verdict = Verdict::OK;

    std::cout << "  [3A] Контроль чувствительности (чистая 2-адическая T-функция без сдвигов вправо):\n";
    sec_verdict = merge_verdict(sec_verdict, test_jacobian_rank_subtest(0, 0, 1, "Pure 2-adic T-func (word p)", N_JACOBIAN_TRIALS, Z_CRIT, true).verdict);
    sec_verdict = merge_verdict(sec_verdict, test_jacobian_rank_subtest(0, 1, 1, "Pure 2-adic T-func (word g)", N_JACOBIAN_TRIALS, Z_CRIT, true).verdict);

    struct SubtestSpec {
        int gen_id;
        int word_idx;
        int depth;
        const char* label;
    };

    const SubtestSpec specs[NUM_SUBTESTS] = {
        {1, 0, 1, "cldiff_v1 (word p, depth=1)"},
        {1, 1, 1, "cldiff_v1 (word g, depth=1)"},
        {1, 0, 2, "cldiff_v1 (word p, depth=2)"},
        {1, 1, 2, "cldiff_v1 (word g, depth=2)"},

        {2, 0, 1, "cldiff_v2 (word p, depth=1)"},
        {2, 1, 1, "cldiff_v2 (word g, depth=1)"},
        {2, 2, 1, "cldiff_v2 (word w, depth=1)"},
        {2, 3, 1, "cldiff_v2 (word x, depth=1)"},
        {2, 0, 2, "cldiff_v2 (word p, depth=2)"},
        {2, 1, 2, "cldiff_v2 (word g, depth=2)"},
        {2, 2, 2, "cldiff_v2 (word w, depth=2)"},
        {2, 3, 2, "cldiff_v2 (word x, depth=2)"},

        {3, 0, 1, "cldiff_v3 (word p, depth=1)"},
        {3, 1, 1, "cldiff_v3 (word g, depth=1)"},
        {3, 2, 1, "cldiff_v3 (word w, depth=1)"},
        {3, 3, 1, "cldiff_v3 (word x, depth=1)"},
        {3, 0, 2, "cldiff_v3 (word p, depth=2)"},
        {3, 1, 2, "cldiff_v3 (word g, depth=2)"},
        {3, 2, 2, "cldiff_v3 (word w, depth=2)"},
        {3, 3, 2, "cldiff_v3 (word x, depth=2)"}
    };

    std::cout << "\n  [3B] Генераторы cldiff (глубина 1 и 2 шага по каждому входному слову):\n";
    double sum_z2 = 0.0;
    for (int i = 0; i < NUM_SUBTESTS; ++i) {
        const JacobianResult res = test_jacobian_rank_subtest(
            specs[i].gen_id, specs[i].word_idx, specs[i].depth,
            specs[i].label, N_JACOBIAN_TRIALS, Z_CRIT, false);
        sec_verdict = merge_verdict(sec_verdict, res.verdict);
        sum_z2 += res.z_score * res.z_score;
    }

    // Приближённый омнибус-тест Sum_{i=1}^{20} Z_i^2 ~ chi^2(df = 20):
    // так как глубины 1 и 2 для одного и того же генератора и слова используют
    // одинаковую структуру раунда, распределение chi^2(20) является приближённым.
    const double omnibus_p = chi2_p_value(sum_z2, NUM_SUBTESTS);
    const Verdict v_omni = (omnibus_p >= 0.001) ? Verdict::OK : Verdict::FAIL;
    sec_verdict = merge_verdict(sec_verdict, v_omni);

    std::cout << "\n  [3C] Приближённый омнибус-тест по " << NUM_SUBTESTS
        << " подтестам (учитывая корреляцию глубин 1 и 2):\n"
        << "       Sum(Z_i^2) = " << std::fixed << std::setprecision(2) << sum_z2
        << " (~ chi^2 с df=" << NUM_SUBTESTS << ") | p = " << std::setprecision(4) << omnibus_p
        << " (порог p >= 0.001) -> " << verdict_str(v_omni) << "\n\n";

    return sec_verdict;
}

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::cout << "================================================================================\n";
    std::cout << " CLDIFF v3.0 — ТЕСТ АЛГЕБРАИЧЕСКОЙ ТОПОЛОГИИ И РАНГА НАД F_2 (test4)\n";
    std::cout << "================================================================================\n";

    if (!selftest_math_and_api()) {
        std::cerr << "[FATAL] Внутренняя самопроверка математики F_2 или API cldiff.h не пройдена!\n";
        return 2;
    }
    std::cout << "  [SELFTEST] Гауссова элиминация F_2, константы ранга и API cldiff.h: [OK]\n";
    std::cout << "  [NOTE] Разделы 1, 2 и 3 используют собственные посекционные уровни alpha.\n\n";

    const Verdict v1 = run_section1_topology();
    const Verdict v2 = run_section2_matrix_rank();
    const Verdict v3 = run_section3_jacobian_rank();

    const int warn_count = (v1 == Verdict::WARN ? 1 : 0)
        + (v2 == Verdict::WARN ? 1 : 0)
        + (v3 == Verdict::WARN ? 1 : 0);
    const int fail_count = (v1 == Verdict::FAIL ? 1 : 0)
        + (v2 == Verdict::FAIL ? 1 : 0)
        + (v3 == Verdict::FAIL ? 1 : 0);

    std::cout << "================================================================================\n";
    std::cout << " СВОДКА ПО РАЗДЕЛАМ:\n";
    std::cout << "   Раздел 1 (Топология и косое произведение): " << verdict_str(v1) << "\n";
    std::cout << "   Раздел 2 (Ранг бинарных матриц над F_2)  : " << verdict_str(v2) << "\n";
    std::cout << "   Раздел 3 (Ранг и треугольность Якобиана) : " << verdict_str(v3) << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    if (fail_count > 0) {
        std::cout << " OVERALL RESULT: FAILED (" << fail_count << " section(s) failed, "
            << warn_count << " warning(s))\n";
    }
    else if (warn_count > 0) {
        std::cout << " OVERALL RESULT: PASSED WITH " << warn_count
            << " STRUCTURAL WARNING(S) (0 failures)\n";
    }
    else {
        std::cout << " OVERALL RESULT: PASSED (0 failures, 0 warnings)\n";
    }
    std::cout << "================================================================================\n";

    return (fail_count == 0) ? 0 : 1;
}