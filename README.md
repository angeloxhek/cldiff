# CLDiff — Constant-Free Non-Linear PRNG Family

[🇺🇸 English](#en--english) | [🇷🇺 Русский](#ru--русский)

<div align="center">
  <img src="https://img.shields.io/badge/C99%2FC11-00599C?style=for-the-badge&logo=c&logoColor=white" />
  <img src="https://img.shields.io/badge/C%2B%2B20-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" />
  <img src="https://img.shields.io/badge/OSDev-000000?style=for-the-badge&logo=linux&logoColor=white" />
  <img src="https://img.shields.io/badge/Freestanding-Success?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%7C%2080%20GB%2Fs-blueviolet?style=for-the-badge" />
</div>

---

## EN / English

**CLDiff (v3.0)** is a lightweight, single-header, **100% freestanding family of non-linear pseudo-random number generators (PRNGs)** designed for **OSDev**, kernel subsystems, embedded firmware, high-throughput simulations, and bare-metal environments.

Built upon a hybrid of **Klimov–Shamir 2-adic T-functions** (`x + (x² | 5)`) and **ARX (Add-Rotate-XOR) bit-shift cascades**, CLDiff achieves full-avalanche diffusion and massive SIMD throughput without relying on any "magic" constants, lookup tables, or standard runtime libraries (`libc`, `libm`, `stdlib.h`).

### Key Features

- **100% Freestanding / OSDev Ready:** Single header (`cldiff.h`), zero dynamic allocations, no floating-point operations, no external runtime dependencies. Ready to drop directly into an OS kernel or bootloader.
- **Nothing-Up-My-Sleeve (Constant-Free) Design:** Contains zero arbitrary hexadecimal constants. Uses only minimal structural integers (`0, 1, 2, 3, 5`), where `5` (`101₂`) is the unique minimal-weight constant satisfying the Klimov–Shamir full-period T-function theorem `(C & 5) == 5`.
- **Dual C99/C11 & C++20 Support:**
  - **C++20:** Strongly-typed `template <std::unsigned_integral Ty>` functions.
  - **Pure C (C99/C11):** Type-safe `_Generic` dispatch macros plus explicit `_u8`, `_u16`, `_u32`, `_u64` functions.
- **Scalable Word Widths (`8`, `16`, `32`, `64`-bit):** All shift and rotation distances scale algebraically with `sizeof(Ty)`.
- **Three Specialized Generators in One Header:**
  - **`cldiff` (`v1`) — Fast Scalar Generator:** 2-word state (`p, g`, 128-bit for `uint64_t`). Autonomous Klimov–Shamir counter `p` guarantees a minimum period multiple of $2^w$ with 3 rounds of non-linear ARX mixing (`~0.60 GB/s` single-core, `~6.78 GB/s` 24T).
  - **`cldiffv2` (`v2`) — Ultra-Fast SIMD Block Generator:** 4-word state (`p, g, w, x`, 256-bit for `uint64_t`). Generates **512 words (`4 KB`) per call** via an unrolled AVX2/SIMD-friendly pipeline (`~6.57 GB/s` single-core, **`~80.0 GB/s`** on 24 threads).
  - **`cldiffv3` (`v3`) — Deep-Mixing 5-Round Scalar Generator:** 4-word state (`p, g, w, x`, 256-bit for `uint64_t`). Coupled dual T-functions and 5 full cross-mixed rounds per word for maximum structural margin (`~0.19 GB/s` single-core, `~3.30 GB/s` 24T).
- **Safe & Fast API Variants:** Every generator provides both a zero-overhead `*_fast` kernel (for hot loops) and a pointer-validated wrapper (`cldiff`, `cldiffv2`, `cldiffv3`).

---

### Benchmark & Validation Summary

Tested on Dual Intel Xeon E5-2670 v3 (24 threads, MSVC `/O2 /arch:AVX2`):

| Generator | State (`uint64_t`) | 1-Thread Speed | 24-Thread Speed | PractRand Standard | PractRand Expanded (`-te 1 -tf 2`) | PractRand Seeding (`-ttseed64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cldiff` (`v1`)** | 128-bit (`p, g`) | `0.603 GB/s` | `6.784 GB/s` | **Passed (> 4 TB)** | Passed | **Passed ($2^{29}$ seeds)** |
| **`cldiffv2` (`v2`)** | 256-bit (`p, g, w, x`) | **`6.571 GB/s`** | **`79.852 GB/s`** | **Passed (> 8 TB)** | **Passed (64 GB, 1806 tests)** | **Passed ($2^{29}$ seeds)** |
| **`cldiffv3` (`v3`)** | 256-bit (`p, g, w, x`) | `0.189 GB/s` | `3.303 GB/s` | **Passed (> 2 TB)** | Passed | **Passed ($2^{29}$ seeds)** |

---

### Repository Layout

- **`cldiff.h`** — Single-header freestanding implementation (`v1`, `v2`, `v3`) for C99/C11 and C++20
- **`CMakeLists.txt`** — Cross-platform CMake build configuration for all verification suites
- **`test.cpp`** — High-speed binary stream generator for `stdout` pipes (`PractRand`, `Dieharder`, `TestU01`)
- **`test2.cpp`** — Multi-threaded throughput & latency benchmark suite (1T vs. Multi-Threaded)
- **`test3.cpp`** — Strict Avalanche Criterion (SAC) & Binomial(64, 0.5) Hamming-weight distribution suite (including `0`-seed and sparse states)
- **`test4.cpp`** — Algebraic topology, Klimov–Shamir T-function verification, functional graph decomposition, $\mathbb{F}_2$ binary matrix rank (`Full64`, `LowBytePack`, `LSB`, `MSB`), and discrete Jacobian rank/triangularity suite
- **`test5.cpp`** — Advanced structural & cryptanalytic test suite: Strict per-bit BIC, multi-bit/carry differentials, exact Walsh–Hadamard (FWHT) spectrum on $2^{16}$, 64-bit Matsui linear analysis, preimage census, and 2-adic Hensel inversion analysis

---

### Quick Start (Build & Run Tests)

```bash
cmake -B build
cmake --build build --config Release
```

Run the verification suites (Windows / Linux):
```bash
./build/Release/test2   # Throughput & latency benchmark
./build/Release/test3   # SAC & Hamming-weight distribution suite
./build/Release/test4   # Algebraic topology, F_2 matrix rank & Jacobian suite
./build/Release/test5   # BIC, differentials, FWHT, preimage & inversion suite
```

Piping raw stream into **PractRand**:
```bash
./build/Release/test v2 | RNG_test stdin64 -tlmax 1TB -multithreaded
```

---

### Usage Example (C / C++ / OS Kernel)

```c
#include "cldiff.h"

// 1. Scalar generation (v1: 2 words, v3: 4 words)
uint64_t p = 0x123456789ABCDEF0ULL, g = 0xFEDCBA9876543210ULL;
uint64_t w = 0x0F1E2D3C4B5A6978ULL, x = 0x8796A5B4C3D2E1F0ULL;

uint64_t val_v1 = cldiff_fast(&p, &g);           // Fast scalar step
uint64_t val_v3 = cldiffv3_fast(&p, &g, &w, &x); // 5-round deep-mixed step

// 2. High-speed 4 KB block generation (v2: 512 x uint64_t per call)
alignas(64) uint64_t block[CLDIFF_H_V2_BLOCK_SIZE];
cldiffv2_fast(&p, &g, &w, &x, block);
```

---

## RU / Русский

**CLDiff (v3.0)** — легковесное однофайловое, **полностью независимое (100% freestanding) семейство нелинейных генераторов псевдослучайных чисел (ГПСЧ)**, разработанное для **OSDev**, подсистем ядра ОС, встраиваемых систем, высокопроизводительных симуляций и bare-metal окружений.

Архитектура построена на гибриде **2-адических T-функций Климова–Шамира** (`x + (x² | 5)`) и **нелинейных ARX-каскадов** (сложение по модулю $2^w$, битовые сдвиги, циклические вращения и XOR), обеспечивая полный лавинный эффект и высокую скорость SIMD-генерации без использования «магических» констант, таблиц подстановки или стандартной библиотеки Си (`libc`, `libm`, `stdlib.h`).

### Основные возможности

- **100% Freestanding (без libc):** Один заголовочный файл (`cldiff.h`), отсутствие динамических аллокаций, операций с плавающей точкой и внешних зависимостей. Готов к прямому включению в ядро ОС или загрузчик.
- **Честный дизайн без «магических» констант (Nothing-Up-My-Sleeve):** В коде нет ни одной произвольной 64-битной константы — используются только малые структурные числа (`0, 1, 2, 3, 5`), где `5` (`101₂`) однозначно задаётся теоремой Климова–Шамира `(C & 5) == 5` как константа минимального веса Хэмминга, гарантирующая полный период T-функции $2^w$.
- **Поддержка Pure C (C99/C11) и C++20:**
  - **C++20:** Шаблоны `template <std::unsigned_integral Ty>`.
  - **Pure C (C99/C11):** Типобезопасная диспетчеризация через `_Generic`, а также явные функции `_u8`, `_u16`, `_u32`, `_u64`.
- **Масштабируемая разрядность (`8`, `16`, `32`, `64` бит):** Все константы сдвигов и вращений автоматически вычисляются на этапе компиляции пропорционально разрядности слова.
- **Три специализированных генератора в одном заголовке:**
  - **`cldiff` (`v1`) — Быстрый скалярный генератор:** Состояние из 2 слов (`p, g`, 128 бит для `uint64_t`). Автономный счётчик Климова–Шамира `p` делает длину каждого цикла состояний кратной $2^w$, а 3 раунда ARX-перемешивания обеспечивают быструю диффузию (`~0.60 ГБ/с` на 1 ядро, `~6.78 ГБ/с` на 24 потоках).
  - **`cldiffv2` (`v2`) — Сверхбыстрый блочный SIMD-генератор:** Состояние из 4 слов (`p, g, w, x`, 256 бит для `uint64_t`). Генерирует блок из **512 слов (`4 КБ`) за вызов**, векторизуясь под AVX2/SIMD (`~6.57 ГБ/с` на 1 ядро, **`~80.0 ГБ/с`** на 24 потоках).
  - **`cldiffv3` (`v3`) — 5-раундовый скалярный генератор глубокого перемешивания:** Состояние из 4 слов (`p, g, w, x`, 256 бит для `uint64_t`). Нелинейно сцепленные двойные T-функции и 5 полных раундов на каждое выходное слово (`~0.19 ГБ/с` на 1 ядро, `~3.30 ГБ/с` на 24 потоках).

---

### Структура репозитория

- **`cldiff.h`** — Единственный заголовочный файл с реализацией `v1`, `v2`, `v3` (C99/C11 и C++20)
- **`CMakeLists.txt`** — Кроссплатформенная конфигурация сборки CMake для всех тестов
- **`test.cpp`** — Утилита потоковой генерации бинарных данных в `stdout` (для `PractRand`, `Dieharder`, `TestU01`)
- **`test2.cpp`** — Многопоточный бенчмарк пропускной способности и латентности
- **`test3.cpp`** — Проверка строгого лавинного критерия (SAC) и распределения весов Хэмминга `Binomial(64, 0.5)` (включая нулевые и разреженные состояния)
- **`test4.cpp`** — Тест алгебраической топологии, критерия Климова–Шамира, декомпозиции графа переходов, ранга бинарных матриц над полем Галуа $\mathbb{F}_2$ и ранга/треугольности дискретного Якобиана
- **`test5.cpp`** — Продвинутый структурный и криптоаналитический пакет: строгий побитовый BIC, многобитные и переносные дифференциалы, полный спектр Уолша–Адамара (FWHT) на $2^{16}$, 64-битный линейный анализ Мацуи, анализ прообразов и 2-адического обращения Гензеля

---

### Быстрый запуск тестов (Windows / Linux)

```bash
cmake -B build
cmake --build build --config Release
```

После сборки в `build/Release/` (или `build/`) будут доступны 5 исполняемых файлов:
- `test` — Потоковый генератор в `stdout` (`--v1`, `--v2`, `--v3`)
- `test2` — Бенчмарк скорости (1 поток и все ядра процессора)
- `test3` — Тест лавинного эффекта (SAC) и распределения весов Хэмминга
- `test4` — Тест алгебраической топологии, ранга матриц над $\mathbb{F}_2$ и Якобиана
- `test5` — Продвинутый пакет криптоанализа (BIC, дифференциалы, FWHT, Мацуи, инверсия Гензеля)

---

### Лицензия и связанные проекты

- Библиотека распространяется под лицензией **MIT**.
- Основной проект-потребитель: **[AOS](https://github.com/angeloxhek/AOS)** — кастомная операционная система с нуля.

> *Love and kisses to everyone! I hope you enjoy my projects.* 🤍