// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// ============================================================================
// CUDA error text with a hint for the causes users actually hit
// (no/old driver, no GPU, GPU older than the fat binary supports).
// ============================================================================

#include <string>
#include <cuda_runtime.h>

// Oldest compute capability the fat binary has code for (see ARCHS in build.sh).
static const int VANITY_MIN_CC = 75;

inline std::string cudaErrorWithHint(cudaError_t err) {
    std::string msg = std::string(cudaGetErrorName(err)) + ": " + cudaGetErrorString(err);
    switch (err) {
    case cudaErrorInsufficientDriver:
        msg += "\n  Hint: install or update the NVIDIA driver. This build needs a driver"
               "\n        that supports CUDA " + std::to_string(CUDART_VERSION / 1000) + "."
               + std::to_string((CUDART_VERSION % 1000) / 10) + " or newer.";
        break;
    case cudaErrorNoDevice:
        msg += "\n  Hint: no NVIDIA GPU is visible. Check that one is installed and that"
               "\n        CUDA_VISIBLE_DEVICES isn't hiding it.";
        break;
    case cudaErrorNoKernelImageForDevice:
    case cudaErrorUnsupportedPtxVersion:
        msg += "\n  Hint: this GPU or driver is too old for this build. It needs a Turing"
               "\n        (RTX 20xx / GTX 16xx) or newer GPU and a current NVIDIA driver.";
        break;
    default:
        break;
    }
    return msg;
}
