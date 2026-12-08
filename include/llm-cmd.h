/*
 * llm-cmd.h - Node-level commands driving the generative LLM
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

#ifndef LLM_CMD_H
#define LLM_CMD_H

#include <stddef.h>
#include <stdint.h>

/* Commands understood on the /llm node, routed by network_command():
 *   gen <prompt>        autoregressive generation from <prompt>
 *   genx <t> <k> <p> <max> <seed> <prompt...>   top-k/top-p streaming gen
 *   bpe <corpus> <n>   train + install a BPE merge table
 *   train <path>        SGD training on the tokenized text file <path>
 *   llm save <path>     save the generative model (.llm v3, sealed)
 *   llm load <path>     load a .llm model (transactional)
 *   llm slice A:B       pipeline shard: run only blocks A..B (phase 1.5)
 *   llm kvreset         reset the KV-cache
 *   llm step <pos> token <id>     one pipeline step, input = token emb
 *   llm step <pos> vec v0,...,v31 one pipeline step, input = hidden vec
 *   llm sample <t> <k> <p> <seed> sample next token from the last step
 *   llm tok2text i0,i1,...        decode token ids to text
 * llm_node_command() answers with a short status line in *out (malloc'd,
 * caller frees) and returns 0 on success, an errno-style code otherwise. */
int llm_node_command(const char *cmd, char **out, size_t *outlen);

/* Last generated text (for network_status), "" when none. */
const char *llm_last_output(void);

/* Phase 1.5: last pipeline step results for network_status/orchestrator.
 * llm_last_hidden() copies the D-wide output hidden vector (phase 1.5)
 * and returns its width; llm_last_next() returns the last sampled token
 * id (or 0). */
#define LLM_CMD_HIDDEN_MAX 64
size_t llm_last_hidden(float *out, size_t cap);
uint16_t llm_last_next(void);

/* Non-zero when a "llm sample" ran since the last kvreset (token 0 is
 * a valid sample, so validity is tracked separately). */
int llm_has_next(void);

#endif /* LLM_CMD_H */
