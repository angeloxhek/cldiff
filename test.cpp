#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <cctype>

#define NOMINMAX
#include <windows.h>

#include "cldiff.h"

constexpr size_t BUFFER_WORDS = 16384;
constexpr DWORD  BUFFER_BYTES = static_cast<DWORD>(BUFFER_WORDS * sizeof(uint64_t));

static_assert(CLDIFF_H_V2_BLOCK_SIZE > 0,
    "CLDIFF_H_V2_BLOCK_SIZE must be greater than 0.");
static_assert((CLDIFF_H_V2_BLOCK_SIZE& (CLDIFF_H_V2_BLOCK_SIZE - 1)) == 0,
    "CLDIFF_H_V2_BLOCK_SIZE must be a power of 2.");
static_assert(BUFFER_WORDS% CLDIFF_H_V2_BLOCK_SIZE == 0,
    "BUFFER_WORDS must be an exact multiple of CLDIFF_H_V2_BLOCK_SIZE.");
static_assert((CLDIFF_H_V2_BLOCK_SIZE * sizeof(uint64_t)) % 64 == 0,
    "Each V2 output block must preserve 64-byte alignment.");

static void disable_power_throttling() noexcept {
    HANDLE hProc = GetCurrentProcess();
    SetPriorityClass(hProc, ABOVE_NORMAL_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    PROCESS_POWER_THROTTLING_STATE pt{};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    pt.StateMask = 0;
    SetProcessInformation(hProc, ProcessPowerThrottling, &pt, sizeof(pt));
}

static bool parse_u64_arg(const char* str, uint64_t& out) noexcept {
    if (!str) return false;
    while (std::isspace(static_cast<unsigned char>(*str))) {
        ++str;
    }
    if (*str == '\0' || *str == '-') return false;

    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(str, &end, 0);
    if (errno != 0 || end == str || *end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

static bool write_all(HANDLE h, const void* data, DWORD size, DWORD& out_error) noexcept {
    const BYTE* p = static_cast<const BYTE*>(data);
    while (size != 0) {
        DWORD written = 0;
        if (!WriteFile(h, p, size, &written, nullptr)) {
            out_error = GetLastError();
            return false;
        }
        if (written == 0) {
            out_error = ERROR_WRITE_FAULT;
            return false;
        }
        p += written;
        size -= written;
    }
    out_error = ERROR_SUCCESS;
    return true;
}

static bool selftest_v2_overwrite_contract() noexcept {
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

static void print_usage() {
    std::cerr << "Использование: test.exe [<1|2|3|v1|v2|v3> [p] [g] [w] [x]]\n"
        << "  По умолчанию: версия v3, детерминированное состояние p=0, g=0, w=0, x=0.\n"
        << "  Формат seed:  беззнаковое 64-битное целое (например: 123, 0xFF или 077).\n"
        << "  Формат потока: бинарный поток 64-битных слов без заголовка (little-endian).\n"
        << "  Пример:       test.exe v3 | RNG_test.exe stdin64 -tlmax 4TB -multithreaded\n";
}

int main(int argc, char* argv[]) {
    SetConsoleOutputCP(CP_UTF8);

    if (argc > 6) {
        std::cerr << "Ошибка: слишком много аргументов.\n";
        print_usage();
        return 1;
    }

    int version = 3;
    if (argc >= 2) {
        if (std::strcmp(argv[1], "1") == 0 || std::strcmp(argv[1], "v1") == 0) {
            version = 1;
        }
        else if (std::strcmp(argv[1], "2") == 0 || std::strcmp(argv[1], "v2") == 0) {
            version = 2;
        }
        else if (std::strcmp(argv[1], "3") == 0 || std::strcmp(argv[1], "v3") == 0) {
            version = 3;
        }
        else {
            std::cerr << "Ошибка: неизвестная версия генератора '" << argv[1] << "'.\n";
            print_usage();
            return 1;
        }
    }

    uint64_t p = 0, g = 0, w = 0, x = 0;
    if ((argc >= 3 && !parse_u64_arg(argv[2], p)) ||
        (argc >= 4 && !parse_u64_arg(argv[3], g)) ||
        (argc >= 5 && !parse_u64_arg(argv[4], w)) ||
        (argc >= 6 && !parse_u64_arg(argv[5], x))) {
        std::cerr << "Ошибка: некорректное значение 64-битного seed-аргумента.\n";
        print_usage();
        return 1;
    }

    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut == NULL || hOut == INVALID_HANDLE_VALUE) {
        std::cerr << "Ошибка: не удалось получить дескриптор стандартного вывода (stdout).\n";
        return 2;
    }

    if (GetFileType(hOut) == FILE_TYPE_CHAR) {
        DWORD console_mode = 0;
        if (GetConsoleMode(hOut, &console_mode)) {
            std::cerr << "Отказ: стандартный вывод (stdout) подключён к интерактивной консоли.\n"
                << "Перенаправьте бинарный поток в конвейер (|) или файл (>).\n\n";
            print_usage();
            return 1;
        }
    }

    if (version == 2 && !selftest_v2_overwrite_contract()) {
        std::cerr << "Ошибка: cldiffv2_fast не прошёл самопроверку полной перезаписи блока.\n";
        return 2;
    }

    disable_power_throttling();

    alignas(64) static uint64_t buffer[BUFFER_WORDS];
    DWORD write_err = ERROR_SUCCESS;

    if (version == 1) {
        uint64_t lp = p, lg = g;
        for (;;) {
            for (size_t i = 0; i < BUFFER_WORDS; ++i) {
                uint64_t tp = lp, tg = lg;
                buffer[i] = cldiff_fast(&tp, &tg);
                lp = tp; lg = tg;
            }
            if (!write_all(hOut, buffer, BUFFER_BYTES, write_err)) break;
        }
    }
    else if (version == 2) {
        uint64_t lp = p, lg = g, lw = w, lx = x;
        for (;;) {
            for (size_t i = 0; i < BUFFER_WORDS; i += CLDIFF_H_V2_BLOCK_SIZE) {
                uint64_t tp = lp, tg = lg, tw = lw, tx = lx;
                cldiffv2_fast(&tp, &tg, &tw, &tx, &buffer[i]);
                lp = tp; lg = tg; lw = tw; lx = tx;
            }
            if (!write_all(hOut, buffer, BUFFER_BYTES, write_err)) break;
        }
    }
    else {
        uint64_t lp = p, lg = g, lw = w, lx = x;
        for (;;) {
            for (size_t i = 0; i < BUFFER_WORDS; ++i) {
                uint64_t tp = lp, tg = lg, tw = lw, tx = lx;
                buffer[i] = cldiffv3_fast(&tp, &tg, &tw, &tx);
                lp = tp; lg = tg; lw = tw; lx = tx;
            }
            if (!write_all(hOut, buffer, BUFFER_BYTES, write_err)) break;
        }
    }

    if (write_err == ERROR_BROKEN_PIPE || write_err == ERROR_NO_DATA) {
        return 0;
    }

    std::cerr << "Ошибка записи в выходной поток (Win32 код: " << write_err << ").\n";
    return 2;
}