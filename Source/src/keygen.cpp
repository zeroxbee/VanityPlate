// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate frontend: secure random bytes (see keygen.h).
#include "keygen.h"
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <sys/random.h>
#include <cerrno>
#endif

void secureRandom(uint8_t* buf, size_t n) {
#ifdef _WIN32
    if (!BCRYPT_SUCCESS(BCryptGenRandom(nullptr, buf, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG)))
        throw std::runtime_error("the system random generator (BCryptGenRandom) failed");
#else
    size_t done = 0;
    while (done < n) {
        const ssize_t got = getrandom(buf + done, n - done, 0);
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("the system random generator (getrandom) failed");
        }
        done += (size_t)got;
    }
#endif
}

void wipe(void* p, size_t n) {
    volatile uint8_t* v = (volatile uint8_t*)p;
    while (n--) *v++ = 0;
}
