/*
 * llm.h - Generative Language Model (mini transformer) for the LLM Translator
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

/** @file llm.h
 *  @brief Generative language model (transformer, phase 1.1 of the roadmap)
 *
 *  A small but real autoregressive language model: BPE tokenizer (vocab
 *  up to 8k), token + position embeddings, a causal multi-head
 *  self-attention transformer with a KV-cache for streaming decode,
 *  a vocabulary head, and top-k / top-p sampling.  Training is a full
 *  manual backpropagation of the cross-entropy loss with SGD, so the
 *  model really learns the corpus instead of echoing it.
 *
 *  Pure C23/POSIX + libm: no Hurd dependency, the suite runs on any
 *  system, exactly like neuron.c.
 */

#ifndef LLM_H
#define LLM_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

/*****************************************************************************
 *                                                                           *
 *                         CONSTANT DEFINITIONS                             *
 *                                                                           *
 *****************************************************************************/

/* --- Vocabulary: one id per byte, three control tokens, then BPE merges */
#define LLM_TOK_BOS   256u   /**< beginning of sequence */
#define LLM_TOK_EOS   257u   /**< end of sequence (stop token) */
#define LLM_TOK_PAD   258u   /**< padding (never generated) */
#define LLM_TOK_FIRST_MERGE 259u
#define LLM_VOCAB     8192u  /**< 8k BPE vocabulary (roadmap: 8k-32k) */
#define LLM_BPE_MAX_MERGES (LLM_VOCAB - LLM_TOK_FIRST_MERGE)

/* --- Architecture (kept small: this runs on a Hurd translator) ---- */
#define LLM_D_MODEL   32u    /**< residual stream width */
#define LLM_HEADS     4u     /**< attention heads (D_MODEL % HEADS == 0) */
#define LLM_D_HEAD    (LLM_D_MODEL / LLM_HEADS)
#define LLM_D_FF      64u    /**< feed-forward hidden width */
#define LLM_BLOCKS    2u     /**< transformer blocks */
#define LLM_MAX_SEQ   4096u  /**< context length in tokens (roadmap: 4k) */
#define LLM_TRAIN_SEQ 256u   /**< training window: sizes the scratch buffers */

/* --- Model file format -------------------------------------------- */
#define LLM_FILE_MAGIC    0x4C4C4D31u   /* 'L' 'L' 'M' '1' */
#define LLM_FILE_VERSION  3u   /* v3: checksum (SHA-256) + traininfo trailer;
                                  v2: BPE merges, no checksum; v1: bytes only */
/* v3 trailer after the payload: traininfo then the 32-byte digest.
 * traininfo = { double lr; uint64_t epochs; double loss; int64_t at } */
#define LLM_TRAININFO_BYTES 32u
#define LLM_FILE_MAX_BYTES (64u * 1024u * 1024u)  /* hard load bound */

/** Per-block parameter count, in floats: ln1 gamma, Wq, Wk, Wv, Wo,
 *  ln2 gamma, W1, b1, W2, b2. */
#define LLM_BLOCK_FLOATS (LLM_D_MODEL + 4u * LLM_D_MODEL * LLM_D_MODEL \
    + LLM_D_MODEL + LLM_D_MODEL * LLM_D_FF + LLM_D_FF \
    + LLM_D_FF * LLM_D_MODEL + LLM_D_MODEL)

/** Total parameter count, in floats. */
#define LLM_PARAM_FLOATS (LLM_VOCAB * LLM_D_MODEL \
    + LLM_MAX_SEQ * LLM_D_MODEL + LLM_BLOCKS * LLM_BLOCK_FLOATS \
    + LLM_D_MODEL + LLM_VOCAB * LLM_D_MODEL + LLM_VOCAB)

/** KV-cache floats: [BLOCKS][2][LLM_MAX_SEQ][D] (K then V). */
#define LLM_KV_FLOATS ((size_t)LLM_BLOCKS * 2u * LLM_MAX_SEQ * LLM_D_MODEL)


/*****************************************************************************
 *                                                                           *
 *                          DATA STRUCTURES                                 *
 *                                                                           *
 *****************************************************************************/

/** Generative language model.  All parameters, gradients, scratch,
 *  the KV-cache and the BPE merge table live in one contiguous memory
 *  block (same design as CompactNeuralNetwork). */
typedef struct LlmModel {
    float *params;        /**< LLM_PARAM_FLOATS parameters */
    float *grads;         /**< same layout, gradients */
    float *scratch;       /**< forward/backward activations (LLM_TRAIN_SEQ) */
    float *kv;            /**< [BLOCKS][2][LLM_MAX_SEQ][D] K/V cache */
    uint16_t *bpe_a;      /**< merge left  ids, LLM_BPE_MAX_MERGES entries */
    uint16_t *bpe_b;      /**< merge right ids */
    size_t   n_merges;    /**< active merges (vocab = 259 + n_merges) */
    size_t   kv_len;      /**< cached positions (decode state) */
    /* traininfo, persisted in .llm v3 (roadmap phase 1.4) */
    double   train_lr;    /**< lr of the last training run */
    uint64_t train_epochs;/**< steps of the last training run */
    double   train_loss;  /**< final loss of the last training run */
    int64_t  train_at;    /**< unix time of the last training run */
    bool     has_train_info;
    /* phase 1.5: pipeline-parallel block range (sharding between /llm) */
    unsigned blk_lo;      /**< first transformer block run locally */
    unsigned blk_hi;      /**< last transformer block run locally */
    void  *mem;           /**< the single allocated block */
    size_t mem_size;
    bool   initialized;
} LlmModel;

/* Parameter offsets inside params[], computed by llm_layout(). */
typedef struct LlmLayout {
    size_t tok_emb;       /* [VOCAB][D] */
    size_t pos_emb;       /* [MAX_SEQ][D] */
    size_t block;         /* [BLOCKS][LLM_BLOCK_FLOATS] */
    size_t lnf_g;         /* [D] final norm gain */
    size_t head_w;        /* [VOCAB][D] */
    size_t head_b;        /* [VOCAB] */
} LlmLayout;


/*****************************************************************************
 *                                                                           *
 *                      FUNCTION DECLARATIONS                              *
 *                                                                           *
 *****************************************************************************/

/**
 * @brief Initialize a model with deterministic pseudo-random weights
 *
 * Zero-initialize the object before first use.  Reinitialization is
 * transactional: on failure the previous model is preserved.
 * Weights are seeded exactly like network_init() (seed = i * Knuth's
 * constant, range [-0.2, 0.2]); norm gains are 1, biases 0.
 *
 * @param m Pointer to model structure
 * @return  0 on success, -1 on error (errno set)
 */
int llm_init(LlmModel *m);

/** @brief Free all model resources */
void llm_free(LlmModel *m);

/** @brief Parameter layout (offsets into params[]) */
LlmLayout llm_layout(void);

/* --- Byte-level tokenizer (low level; BPE sits on top) ------------ */

/**
 * @brief Tokenize text: one id per byte (UTF-8 passes through as bytes)
 * @param text    NUL-terminated text
 * @param ids     output array of at least max_ids entries
 * @param max_ids capacity of ids
 * @return number of ids written (truncated to max_ids)
 */
size_t llm_tokenize(const char *text, uint16_t *ids, size_t max_ids);

/**
 * @brief Detokenize: ids back to bytes; BOS/EOS/PAD are skipped
 * @return number of bytes written (out is always NUL-terminated)
 */
size_t llm_detokenize(const uint16_t *ids, size_t n, char *out, size_t outsz);

/* --- BPE tokenizer (phase 1.1) ------------------------------------ */

/**
 * @brief Train a BPE merge table from a corpus (greedy pair counting)
 *
 * Starts from bytes and repeatedly merges the most frequent adjacent
 * pair into id 259, 260, ... until max_merges merges or no pair occurs
 * twice.  Deterministic: ties break on the smallest pair.
 *
 * @param text       corpus (need not be NUL-terminated)
 * @param len        corpus length in bytes
 * @param a          output: merge left ids  (capacity max_merges)
 * @param b          output: merge right ids (capacity max_merges)
 * @param max_merges capacity of a/b, capped at LLM_BPE_MAX_MERGES
 * @param n_merges   output: number of merges written
 * @return 0 on success, -1 on error (errno set)
 */
int llm_bpe_train(const char *text, size_t len,
                  uint16_t *a, uint16_t *b, size_t max_merges,
                  size_t *n_merges);

/**
 * @brief Install a BPE merge table into the model (copies the pairs)
 * @return 0 on success, -1 on error (errno set)
 */
int llm_bpe_install(LlmModel *m, const uint16_t *a, const uint16_t *b,
                    size_t n_merges);

/**
 * @brief BPE-encode text with the model's merge table (byte fallback
 *        when the model has no merges)
 * @return number of ids written (truncated to max_ids)
 */
size_t llm_encode(const LlmModel *m, const char *text,
                  uint16_t *ids, size_t max_ids);

/**
 * @brief Decode ids (bytes or merge ids) back to text
 * @return number of bytes written (out is always NUL-terminated)
 */
size_t llm_decode(const LlmModel *m, const uint16_t *ids, size_t n,
                  char *out, size_t outsz);

/* --- Forward / KV-cache -------------------------------------------- */

/* Full forward over a window (n <= LLM_TRAIN_SEQ); test hook, also used
 * internally by llm_loss/llm_train. */
void llm_forward(LlmModel *m, const uint16_t *ids, size_t n);

/** @brief Probabilities of scratch row t (test hook) */
float *llm_probs_row(LlmModel *m, size_t t);

/** @brief Reset the KV-cache (start of a new decode) */
void llm_kv_reset(LlmModel *m);

/**
 * @brief Restrict the model to a block range (phase 1.5 sharding)
 * @param lo first block, hi last block (0 <= lo <= hi < LLM_BLOCKS)
 * @return 0 on success, -1 on error (errno EINVAL)
 */
int llm_slice(LlmModel *m, unsigned lo, unsigned hi);

/**
 * @brief Incremental forward over the configured block range.
 *
 * If xin is NULL and blk_lo == 0, the input is the embedding of token
 * id at position pos; otherwise xin is the D-wide hidden vector coming
 * from the previous shard.  The KV-cache of the covered blocks is
 * updated; when blk_hi == LLM_BLOCKS-1 the head is also applied and
 * scratch row 0 holds the next-token probabilities.  The output hidden
 * vector is llm_hidden_row().
 */
void llm_forward_step_x(LlmModel *m, const float *xin, uint16_t id,
                        size_t pos);

/** @brief Output hidden vector of the last llm_forward_step_x (D floats) */
float *llm_hidden_row(LlmModel *m);

/** @brief Sample the next token from scratch row 0 (phase 1.5) */
uint16_t llm_sample_row0(LlmModel *m, double temperature, uint32_t top_k,
                         double top_p, uint32_t seed);

/**
 * @brief Incremental forward of one token at position pos
 *
 * Fills the KV-cache entry for pos and the logits/probabilities of
 * that position in scratch row 0 (LOGIT(m,0,v) / PROB(m,0,v)).
 * Numerically identical to a full llm_forward() on the same prefix
 * (verified by test_llm at 1e-5).  pos must be < LLM_MAX_SEQ.
 */
void llm_forward_step(LlmModel *m, uint16_t id, size_t pos);

/**
 * @brief Mean cross-entropy loss of the next-token prediction over the
 *        last min(n, LLM_TRAIN_SEQ) tokens
 * @return loss in nats, or -1 on error
 */
double llm_loss(LlmModel *m, const uint16_t *ids, size_t n);

/**
 * @brief Autoregressive streaming generation from a prompt
 *
 * The prompt is BPE-encoded, fed token by token through the KV-cache,
 * then each new token is sampled from the last position with
 * temperature + top-k + top-p filtering and appended, until EOS,
 * max_new_tokens, the output buffer is full, or the 4k context is
 * exhausted.
 *
 * @param m              initialized model
 * @param prompt         NUL-terminated prompt (may be empty: BOS only)
 * @param out            output buffer, always NUL-terminated
 * @param outsz          capacity of out
 * @param max_new_tokens maximum number of tokens to generate
 * @param temperature    0 = argmax (deterministic), > 0 = sampling
 * @param top_k          keep only the k most likely tokens (0 = off)
 * @param top_p          nucleus: keep the smallest set with cumulative
 *                       probability >= top_p (1.0 = off)
 * @param seed           PRNG seed for sampling (ignored when temp <= 0)
 * @return number of bytes written to out (excluding the NUL)
 */
size_t llm_generate_ex(LlmModel *m, const char *prompt, char *out,
                       size_t outsz, size_t max_new_tokens,
                       double temperature, uint32_t top_k, double top_p,
                       uint32_t seed);

/**
 * @brief Autoregressive generation (compatibility wrapper)
 *
 * Same as llm_generate_ex() with top_k = 0, top_p = 1.0 (pure
 * temperature sampling, as in v1).
 */
size_t llm_generate(LlmModel *m, const char *prompt, char *out,
                    size_t outsz, size_t max_new_tokens,
                    double temperature, uint32_t seed);

/**
 * @brief Train the model on a tokenized corpus with full backprop + SGD
 *
 * Each step draws a deterministic window of the corpus
 * (offset = step * 13 modulo the corpus length), runs forward +
 * backward on it and applies one SGD update (params -= lr * grads).
 * Windows are capped at LLM_TRAIN_SEQ tokens.
 *
 * @param m     initialized model
 * @param ids   tokenized corpus
 * @param n     corpus length in tokens (must be >= 2)
 * @param steps number of SGD steps
 * @param lr    learning rate
 * @return loss of the last window before its update, or -1 on error
 */
double llm_train(LlmModel *m, const uint16_t *ids, size_t n,
                 size_t steps, double lr);

/**
 * @brief Save model parameters + BPE table + traininfo to a .llm v3
 *        file, sealed with a SHA-256 trailer (phase 1.4: immutable,
 *        checksummed artifact)
 * @return 0 on success, -1 on error (errno set)
 */
int llm_save(const LlmModel *m, const char *path);

/**
 * @brief Load a .llm file TRANSACTIONALLY (phase 1.4): v1 (bytes only),
 *        v2 (BPE merges, no checksum) and v3 (checksum + traininfo) are
 *        accepted.  The whole file is read and verified BEFORE the
 *        model is touched: on any error the model is left exactly as it
 *        was, errno is set (EINVAL on bad magic/version/checksum,
 *        EIO on truncated payload, EFBIG beyond LLM_FILE_MAX_BYTES).
 * @return 0 on success, -1 on error (errno set)
 */
int llm_load(LlmModel *m, const char *path);

#endif /* LLM_H */
