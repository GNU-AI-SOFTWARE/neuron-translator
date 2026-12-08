/*
 * sha256.h - SHA-256 (FIPS 180-4) for the neuron translator
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026  GNU AI Project
 * Author: Claire Marie Coralie Énée <claire@gnu-ai.org>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

/** @file sha256.h
 *  @brief Minimal SHA-256 used to seal .llm v3 model files
 *
 *  Pure C23, no dependency; one-shot and streaming interfaces.
 */

#ifndef SHA256_H
#define SHA256_H

#include <stdint.h>
#include <stddef.h>

#define SHA256_DIGEST_SIZE 32u
#define SHA256_BLOCK_SIZE  64u

typedef struct Sha256 {
    uint32_t h[8];              /**< running state */
    uint64_t total_len;         /**< total bytes fed */
    uint8_t  buf[SHA256_BLOCK_SIZE];
    size_t   buf_len;
} Sha256;

/** @brief Start a fresh context */
void sha256_init(Sha256 *c);

/** @brief Feed data */
void sha256_update(Sha256 *c, const void *data, size_t len);

/** @brief Finalize; writes 32 bytes to out */
void sha256_final(Sha256 *c, uint8_t out[SHA256_DIGEST_SIZE]);

/** @brief One-shot convenience */
void sha256(const void *data, size_t len,
            uint8_t out[SHA256_DIGEST_SIZE]);

#endif /* SHA256_H */
