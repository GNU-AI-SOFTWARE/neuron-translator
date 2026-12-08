/*
 * llm-cmd.c - Node-level commands driving the generative LLM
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

#include "llm-cmd.h"
#include "llm.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One generative model per node, lazily initialized. */
static LlmModel g_llm;
static int g_llm_ready;
static char g_last[4096];
/* phase 1.5: last pipeline step results */
static float g_hidden[LLM_D_MODEL];
static size_t g_hidden_n;
static uint16_t g_next;
static int g_next_valid;

static int ensure_llm(void)
{
    if (g_llm_ready)
        return 0;
    if (llm_init(&g_llm) != 0)
        return errno ? errno : ENOMEM;
    g_llm_ready = 1;
    return 0;
}

const char *llm_last_output(void)
{
    return g_last;
}

size_t llm_last_hidden(float *out, size_t cap)
{
    size_t n = g_hidden_n < cap ? g_hidden_n : cap;
    for (size_t i = 0; i < n; i++)
        out[i] = g_hidden[i];
    return g_hidden_n;
}

uint16_t llm_last_next(void)
{
    return g_next;
}

int llm_has_next(void)
{
    return g_next_valid;
}

/* Read a whole text file (bounded), NUL-terminated. */
static char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || sz > 4 * 1024 * 1024) { fclose(f); errno = EMSGSIZE; return NULL; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        errno = EIO;
        return NULL;
    }
    fclose(f);
    buf[sz] = '\0';
    *len = (size_t)sz;
    return buf;
}

static char *status_line(const char *format, ...)
{
    char *buf = malloc(512);
    if (!buf)
        return NULL;
    va_list args;
    va_start(args, format);
    vsnprintf(buf, 512, format, args);
    va_end(args);
    return buf;
}

int llm_node_command(const char *cmd, char **out, size_t *outlen)
{
    if (!cmd || !out || !outlen)
        return EINVAL;
    *out = NULL;
    *outlen = 0;

    if (!strncmp(cmd, "gen ", 4)) {
        const char *prompt = cmd + 4;
        int e = ensure_llm();
        if (e)
            return e;
        size_t w = llm_generate(&g_llm, prompt, g_last, sizeof g_last,
                                64, 0.8, 1);
        *out = status_line("gen: %zu token(s) generated", w);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* genx <temp> <topk> <topp> <max> <seed> <prompt...> — phase 1.1:
     * streaming KV-cache decode with temperature + top-k + top-p. */
    if (!strncmp(cmd, "genx ", 5)) {
        double temp = 0.8;
        unsigned topk = 0, max = 64, seed = 1;
        double topp = 1.0;
        int consumed = 0;
        if (sscanf(cmd + 5, "%lf %u %lf %u %u %n",
                   &temp, &topk, &topp, &max, &seed, &consumed) < 5)
            return EINVAL;
        const char *prompt = cmd + 5 + consumed;
        int e = ensure_llm();
        if (e)
            return e;
        size_t w = llm_generate_ex(&g_llm, prompt, g_last, sizeof g_last,
                                   max, temp, topk, topp, seed);
        *out = status_line("genx: %zu byte(s) generated", w);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* bpe <corpus-path> <n_merges> — train and install a BPE table. */
    if (!strncmp(cmd, "bpe ", 4)) {
        char path[512];
        unsigned nmerges = 0;
        int consumed = 0;
        if (sscanf(cmd + 4, "%511s %u%n", path, &nmerges, &consumed) < 2
            || nmerges == 0 || nmerges > LLM_BPE_MAX_MERGES)
            return EINVAL;
        size_t len = 0;
        char *text = read_file(path, &len);
        if (!text)
            return errno ? errno : EIO;
        int e = ensure_llm();
        if (e) { free(text); return e; }
        uint16_t *a = malloc(nmerges * sizeof *a);
        uint16_t *b = malloc(nmerges * sizeof *b);
        size_t nm = 0;
        if (!a || !b || llm_bpe_train(text, len, a, b, nmerges, &nm) != 0) {
            free(text); free(a); free(b);
            return ENOMEM;
        }
        free(text);
        e = llm_bpe_install(&g_llm, a, b, nm);
        free(a); free(b);
        if (e)
            return e;
        *out = status_line("bpe %s: %zu merges installed (vocab %zu)",
                           path, nm, (size_t)(LLM_TOK_FIRST_MERGE + nm));
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    if (!strncmp(cmd, "train ", 6)) {
        const char *path = cmd + 6;
        size_t len = 0;
        char *text = read_file(path, &len);
        if (!text)
            return errno ? errno : EIO;
        int e = ensure_llm();
        if (e) { free(text); return e; }
        uint16_t *ids = malloc((len + 1) * sizeof *ids);
        if (!ids) { free(text); return ENOMEM; }
        size_t n = llm_tokenize(text, ids, len);
        free(text);
        if (n < 2) { free(ids); return EINVAL; }
        double before = llm_loss(&g_llm, ids, n);
        llm_train(&g_llm, ids, n, 500, 0.05);
        double after = llm_loss(&g_llm, ids, n);
        free(ids);
        *out = status_line("train %s: %zu tokens, loss %.4f -> %.4f",
                           path, n, before, after);
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    if (!strncmp(cmd, "llm save ", 9) || !strncmp(cmd, "llm load ", 9)) {
        int saving = cmd[4] == 's';
        const char *path = cmd + 9;
        int e = ensure_llm();
        if (e)
            return e;
        int ok = saving ? llm_save(&g_llm, path) : llm_load(&g_llm, path);
        if (ok != 0)
            return errno ? errno : EINVAL;
        *out = status_line("llm %s %s: ok", saving ? "save" : "load", path);
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* llm slice A:B — pipeline shard block range (phase 1.5) */
    if (!strncmp(cmd, "llm slice ", 10)) {
        unsigned lo, hi;
        if (sscanf(cmd + 10, "%u:%u", &lo, &hi) != 2)
            return EINVAL;
        int e = ensure_llm();
        if (e)
            return e;
        if (llm_slice(&g_llm, lo, hi) != 0)
            return EINVAL;
        *out = status_line("llm slice %u:%u: ok", lo, hi);
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* llm kvreset */
    if (!strcmp(cmd, "llm kvreset")) {
        int e = ensure_llm();
        if (e)
            return e;
        llm_kv_reset(&g_llm);
        g_hidden_n = 0;
        g_next = 0;
        g_next_valid = 0;
        *out = status_line("llm kvreset: ok");
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* llm step <pos> token <id> | llm step <pos> vec v0,...,vN */
    if (!strncmp(cmd, "llm step ", 9)) {
        unsigned pos;
        int consumed = 0;
        if (sscanf(cmd + 9, "%u %n", &pos, &consumed) != 1)
            return EINVAL;
        const char *mode = cmd + 9 + consumed;
        int e = ensure_llm();
        if (e)
            return e;
        float xin[LLM_D_MODEL];
        uint16_t id = 0;
        if (!strncmp(mode, "token ", 6)) {
            unsigned tid;
            if (sscanf(mode + 6, "%u", &tid) != 1 || tid >= LLM_VOCAB)
                return EINVAL;
            id = (uint16_t)tid;
            llm_forward_step_x(&g_llm, NULL, id, pos);
        } else if (!strncmp(mode, "vec ", 4)) {
            const char *p = mode + 4;
            size_t n = 0;
            while (*p && n < LLM_D_MODEL) {
                char *end;
                double v = strtod(p, &end);
                if (end == p)
                    break;
                xin[n++] = (float)v;
                p = end;
                while (*p == ',' || *p == ' ')
                    p++;
            }
            if (n != LLM_D_MODEL)
                return EINVAL;
            llm_forward_step_x(&g_llm, xin, 0, pos);
        } else
            return EINVAL;
        float *h = llm_hidden_row(&g_llm);
        g_hidden_n = LLM_D_MODEL;
        for (size_t i = 0; i < LLM_D_MODEL; i++)
            g_hidden[i] = h[i];
        *out = status_line("llm step %u: ok", pos);
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* llm sample <temp> <topk> <topp> <seed> */
    if (!strncmp(cmd, "llm sample ", 11)) {
        double temp, topp;
        unsigned topk, seed;
        if (sscanf(cmd + 11, "%lf %u %lf %u", &temp, &topk, &topp, &seed) != 4)
            return EINVAL;
        int e = ensure_llm();
        if (e)
            return e;
        g_next = llm_sample_row0(&g_llm, temp, topk, topp, seed);
        g_next_valid = 1;
        *out = status_line("llm sample: next=%u", g_next);
        if (*out)
            snprintf(g_last, sizeof g_last, "%s", *out);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    /* llm tok2text i0,i1,... */
    if (!strncmp(cmd, "llm tok2text ", 13)) {
        uint16_t ids[256];
        size_t n = 0;
        const char *p = cmd + 13;
        while (*p && n < 256) {
            char *end;
            unsigned long v = strtoul(p, &end, 10);
            if (end == p)
                break;
            ids[n++] = (uint16_t)v;
            p = end;
            while (*p == ',' || *p == ' ')
                p++;
        }
        int e = ensure_llm();
        if (e)
            return e;
        llm_decode(&g_llm, ids, n, g_last, sizeof g_last);
        *out = status_line("llm tok2text: %zu token(s)", n);
        *outlen = *out ? strlen(*out) : 0;
        return *out ? 0 : ENOMEM;
    }
    return EINVAL;
}
