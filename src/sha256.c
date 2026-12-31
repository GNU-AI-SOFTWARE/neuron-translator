/*
 * sha256.c - SHA-256 (FIPS 180-4) for the neuron translator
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

/** @file sha256.c
 *  @brief SHA-256 compression function and streaming API (FIPS 180-4)
 */

#include "sha256.h"

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static const uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t
rotr(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static void
compress(Sha256 *c, const uint8_t block[SHA256_BLOCK_SIZE])
{
    uint32_t w[64];

    for (unsigned i = 0; i < 16; i++)
        w[i] = ((uint32_t)block[4 * i] << 24)
             | ((uint32_t)block[4 * i + 1] << 16)
             | ((uint32_t)block[4 * i + 2] << 8)
             |  (uint32_t)block[4 * i + 3];
    for (unsigned i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18)
                    ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19)
                    ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3];
    uint32_t e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
    for (unsigned i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}

void
sha256_init(Sha256 *c)
{
    static const uint32_t H0[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    memcpy(c->h, H0, sizeof H0);
    c->total_len = 0;
    c->buf_len = 0;
}

void
sha256_update(Sha256 *c, const void *data, size_t len)
{
    const uint8_t *p = data;

    c->total_len += len;
    if (c->buf_len) {
        size_t need = SHA256_BLOCK_SIZE - c->buf_len;
        size_t take = len < need ? len : need;
        memcpy(c->buf + c->buf_len, p, take);
        c->buf_len += take;
        p += take;
        len -= take;
        if (c->buf_len == SHA256_BLOCK_SIZE) {
            compress(c, c->buf);
            c->buf_len = 0;
        }
    }
    while (len >= SHA256_BLOCK_SIZE) {
        compress(c, p);
        p += SHA256_BLOCK_SIZE;
        len -= SHA256_BLOCK_SIZE;
    }
    if (len) {
        memcpy(c->buf, p, len);
        c->buf_len = len;
    }
}

void
sha256_final(Sha256 *c, uint8_t out[SHA256_DIGEST_SIZE])
{
    uint64_t bits = c->total_len * 8u;

    uint8_t pad = 0x80u;
    sha256_update(c, &pad, 1);
    uint8_t zero = 0;
    while (c->buf_len != 56u)
        sha256_update(c, &zero, 1);
    uint8_t lenb[8];
    for (unsigned i = 0; i < 8; i++)
        lenb[i] = (uint8_t)(bits >> (56u - 8u * i));
    sha256_update(c, lenb, 8);
    /* total_len was inflated by the padding; the digest is still right
     * because the length was captured before padding */
    for (unsigned i = 0; i < 8; i++) {
        out[4 * i]     = (uint8_t)(c->h[i] >> 24);
        out[4 * i + 1] = (uint8_t)(c->h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(c->h[i] >> 8);
        out[4 * i + 3] = (uint8_t)(c->h[i]);
    }
}

void
sha256(const void *data, size_t len, uint8_t out[SHA256_DIGEST_SIZE])
{
    Sha256 c;

    sha256_init(&c);
    sha256_update(&c, data, len);
    sha256_final(&c, out);
}


/* --- HMAC-SHA-256 (RFC 2104) ---------------------------------------- */

void hmac_sha256_init(HmacSha256 *h, const uint8_t *key, size_t keylen)
{
    uint8_t k[SHA256_BLOCK_SIZE];
    memset(k, 0, sizeof k);
    if (keylen > SHA256_BLOCK_SIZE) {
        sha256(key, keylen, k);          /* long keys are hashed first */
    } else if (keylen > 0) {
        memcpy(k, key, keylen);
    }
    uint8_t ipad[SHA256_BLOCK_SIZE];
    for (size_t i = 0; i < SHA256_BLOCK_SIZE; i++) {
        ipad[i] = k[i] ^ 0x36;
        h->opad[i] = k[i] ^ 0x5c;
    }
    sha256_init(&h->inner);
    sha256_update(&h->inner, ipad, sizeof ipad);
    /* k and ipad are key material: wipe them */
    memset(k, 0, sizeof k);
    memset(ipad, 0, sizeof ipad);
}

void hmac_sha256_update(HmacSha256 *h, const void *data, size_t len)
{
    sha256_update(&h->inner, data, len);
}

void hmac_sha256_final(HmacSha256 *h, uint8_t out[SHA256_DIGEST_SIZE])
{
    uint8_t inner_digest[SHA256_DIGEST_SIZE];
    sha256_final(&h->inner, inner_digest);
    Sha256 outer;
    sha256_init(&outer);
    sha256_update(&outer, h->opad, sizeof h->opad);
    sha256_update(&outer, inner_digest, sizeof inner_digest);
    sha256_final(&outer, out);
    memset(inner_digest, 0, sizeof inner_digest);
    memset(h, 0, sizeof *h);
}

void hmac_sha256(const uint8_t *key, size_t keylen,
                 const void *data, size_t len,
                 uint8_t out[SHA256_DIGEST_SIZE])
{
    HmacSha256 h;
    hmac_sha256_init(&h, key, keylen);
    hmac_sha256_update(&h, data, len);
    hmac_sha256_final(&h, out);
}

/* --- Seal key -------------------------------------------------------
 * HMAC key for the model seal, from (first hit wins):
 *   env GNUAI_MODEL_KEY      (64 hex chars)
 *   env GNUAI_MODEL_KEY_FILE  (path to a file with 64 hex chars, 0600)
 *   /root/.gnuai-model-key    (64 hex chars, 0600)
 * Without a key the seal degrades to plain SHA-256 (integrity only,
 * legacy behavior).  With a key, sidecars are "hmac:<hex>" and a sealed
 * file whose key is unavailable FAILS CLOSED. */
bool
nn_load_key(uint8_t key[SHA256_DIGEST_SIZE])
{
    char hex[SHA256_DIGEST_SIZE * 2 + 1];
    const char *env = getenv("GNUAI_MODEL_KEY");
    const char *envfile = getenv("GNUAI_MODEL_KEY_FILE");
    const char *path = "/root/.gnuai-model-key";
    FILE *f = NULL;

    if (env != NULL && env[0] != '\0')
      {
        if (strlen(env) != SHA256_DIGEST_SIZE * 2)
            return false;
        memcpy(hex, env, sizeof hex - 1);
        hex[sizeof hex - 1] = '\0';
      }
    else
      {
        if (envfile != NULL && envfile[0] != '\0')
            path = envfile;
        else if (access(path, R_OK) != 0)
            return false;
        f = fopen(path, "r");
        if (f == NULL)
            return false;
        if (fgets(hex, sizeof hex, f) == NULL)
          {
            fclose(f);
            return false;
          }
        fclose(f);
        size_t l = strlen(hex);
        while (l > 0 && (hex[l-1] == '\n' || hex[l-1] == '\r'))
            hex[--l] = '\0';
        if (l != SHA256_DIGEST_SIZE * 2)
            return false;
      }
    for (unsigned i = 0; i < SHA256_DIGEST_SIZE; i++)
      {
        int h, l;
        char hi = hex[i * 2], lo = hex[i * 2 + 1];
        if (hi >= '0' && hi <= '9') h = hi - '0';
        else if (hi >= 'a' && hi <= 'f') h = hi - 'a' + 10;
        else if (hi >= 'A' && hi <= 'F') h = hi - 'A' + 10;
        else return false;
        if (lo >= '0' && lo <= '9') l = lo - '0';
        else if (lo >= 'a' && lo <= 'f') l = lo - 'a' + 10;
        else if (lo >= 'A' && lo <= 'F') l = lo - 'A' + 10;
        else return false;
        key[i] = (uint8_t)((h << 4) | l);
      }
    memset(hex, 0, sizeof hex);
    return true;
}

