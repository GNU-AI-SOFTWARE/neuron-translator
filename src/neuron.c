/*
 * neuron.c - Neural Network Implementation for LLM Translator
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

/*
 * ---------------------------------------------------------------------
 *  DEVELOPER NOTE (Delannoy style)
 * ---------------------------------------------------------------------
 *  Role of this file: it is the CORE of the /llm<N> translator. It holds
 *  the compact sigmoid neural network (a single memory arena,
 *  16-byte aligned, where voltages, states, weights and
 *  input/output buffers live) as well as the binary .nn serialization.
 *
 *  Usage contract:
 *    - a CompactNeuralNetwork object must be zeroed before the
 *      first use (CompactNeuralNetwork net = {0}) ;
 *    - network_init / network_init_sparse are transactional: on
 *      failure, the previously loaded model remains intact ;
 *    - network_load atomically replaces the current model and
 *      frees the old one (including rec_weights and sparse_weights).
 *
 *  Invariants to respect strictly:
 *    - the input_buffer / output_buffer buffers are sized to the
 *      LARGEST layer of the network: thus, any `slice A:B` fits
 *      in memory without overflow (phase E3) ;
 *    - a .nn v4 file can only declare recurrent weights if
 *      total_rec_weights == layer_sizes[dst] * layer_sizes[src], otherwise
 *      the forward pass would read out of bounds ;
 *    - no weight is modified during inference: learning
 *      lives in an external component (train-from-db.py) that emits
 *      .nn files.
 *
 *  Known pitfalls (fixed after audit):
 *    - the old `slice 1:2` test on a 5,100,5 topology overflowed
 *      the output buffer: NEVER shrink the I/O buffer sizes
 *      down to the last layer ;
 *    - the v3 (sparse) loader forgot to free rec_weights when
 *      replacing a model: any model mutation goes
 *      through explicit freeing of both weight arrays.
 * ---------------------------------------------------------------------
 */  /*
  * Developer: Alperen ERKAN 2026 <erkan [at] gnu-ai.org>
 */
/** @file neuron.c
 *  @brief Neural network implementation with memory-efficient design
 *
 *  This file implements a compact sigmoid neural network for the GNU Hurd
 *  translator. It follows Claude Delannoy's educational style with extensive
 *  comments explaining each algorithmic step.
 */

/*****************************************************************************
 *                                                                           *
 *                      MODEL PERSISTENCE — LOAD                             *
 *                                                                           *
 *  Reconstructs a network from a .nn file written by network_save().        *
 *                                                                           *
 *  Every field read from disk is treated as UNTRUSTED input. The load is    *
 *  performed as a transaction: nothing is written into @p net until the     *
 *  whole file has been validated and the arena allocated. On any error      *
 *  @p net is left in its previous state.                                    *
 *                                                                           *
 *  Security rationale (Hurd translator context):                            *
 *  ------------------------------------------------                         *
 *  A translator may be started by any user via settrans(8). If the model    *
 *  file is attacker-controlled, a naive fread()-into-struct loader can      *
 *  cause:                                                                   *
 *    - stack/heap buffer overflow via oversized layer_count,                *
 *    - integer overflow in the arena size computation,                      *
 *    - heap overflow when fread() writes past a too-small allocation.       *
 *                                                                           *
 *  This implementation closes all three classes by:                         *
 *    (a) validating layer_count against MAX_LAYERS before any array write,  *
 *    (b) recomputing totals from the topology and cross-checking them,      *
 *    (c) using overflow-safe size arithmetic and NET_MAX_TOTAL_* guards.    *
 *                                                                           *
 *  Caller contract:                                                         *
 *  ----------------                                                         *
 *    CompactNeuralNetwork net = {0};   (zero-init on first use)             *
 *    if (!network_load(&net, path))    (check errno)                         *
 *                                                                           *
 *                                                                           *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <ctype.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>

#include "neuron.h"
#include "sha256.h"

/* defined in sha256.c: load the model-seal HMAC key (env/file) */
extern bool nn_load_key(uint8_t key[SHA256_DIGEST_SIZE]);


/*****************************************************************************
 *                                                                           *
 *                        MEMORY MANAGEMENT                                *
 *                                                                           *
 *  Uses posix_memalign for SIMD-compatible allocations                    *
 *                                                                           *
 *****************************************************************************/

/**
 * @brief Aligned memory allocation
 * 
 * Allocates memory with specified alignment for SIMD operations.
 * 
 * @param size      Size of memory to allocate
 * @param alignment Alignment requirement (e.g., 16 for SIMD)
 * @return          Pointer to allocated memory, or NULL on failure
 */
static void *aligned_malloc(size_t size, size_t alignment)
{
    void *ptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
}

/**
 * @brief Aligned memory deallocation
 * 
 * @param ptr Pointer to memory to free
 */
static void aligned_free(void *ptr)
{
    free(ptr);
}


/*****************************************************************************
 *                                                                           *
 *                      NETWORK INITIALIZATION                              *
 *                                                                           *
 *  Initializes network topology and allocates contiguous memory block        *
 *                                                                           *
 *****************************************************************************/

static int network_allocate(CompactNeuralNetwork *net,
                uint8_t layer_count,
                const uint16_t *layer_sizes)
{
    /* Input validation */
    if (!net || !layer_sizes) {
        errno = EINVAL;
        return -1;
    }
    
    /* Validate layer count */
    if (layer_count < 2 || layer_count > MAX_LAYERS) {
        errno = EINVAL;
        return -1;
    }
    
    /* Validate each layer size: layer_sizes[] is uint16_t, so the
     * 16-bit ceiling MAX_NEURONS_PER_LAYER (65535) is inherent — only
     * the zero check can actually fire here. */
    for (uint8_t i = 0; i < layer_count; i++) {
        if (layer_sizes[i] == 0) {
            errno = EINVAL;
            return -1;
        }
    }
    
    /* Store topology */
    net->topology.layer_count = layer_count;
    net->topology.input_size = layer_sizes[0];
    net->topology.output_size = layer_sizes[layer_count - 1];
    
    for (uint8_t i = 0; i < layer_count; i++) {
        net->topology.layer_sizes[i] = layer_sizes[i];
    }
    
    /* Set the initial scratch voltage (no other neuron parameters
     * exist: the model is a pure sigmoid feedforward pass). */
    net->topology.reset_potential = RESET_POTENTIAL;
    
    /* Calculate total neuron count */
    net->total_neurons = 0;
    for (uint8_t i = 0; i < layer_count; i++) {
        net->total_neurons += layer_sizes[i];
    }
    
    /* Calculate total weights (sum of layer_i * layer_{i-1}) */
    net->total_weights = 0;
    net->total_biases = 0;
    for (uint8_t i = 1; i < layer_count; i++) {
        net->total_weights += (size_t)layer_sizes[i] * (size_t)layer_sizes[i - 1];
        net->total_biases += layer_sizes[i];
    }
    if (net->total_neurons > NET_MAX_TOTAL_NEURONS ||
        net->total_weights > NET_MAX_TOTAL_WEIGHTS ||
        net->total_biases > NET_MAX_TOTAL_BIASES) {
        errno = EFBIG;
        return -1;
    }
    
    /* Calculate layer offsets */
    net->layer_offsets[0] = 0;
    for (uint8_t i = 1; i < layer_count; i++) {
        net->layer_offsets[i] = net->layer_offsets[i - 1] + layer_sizes[i - 1];
    }
    
    /* Calculate weight offsets */
    if (layer_count > 1) {
        net->weight_offsets[0] = 0;
        for (uint8_t i = 1; i < layer_count - 1; i++) {
            net->weight_offsets[i] = net->weight_offsets[i - 1] +
                                      (size_t)layer_sizes[i] * (size_t)layer_sizes[i - 1];
        }
    }
    
    /* Calculate bias offsets */
    net->bias_offsets[0] = 0;
    for (uint8_t i = 1; i < layer_count; i++) {
        net->bias_offsets[i] = net->bias_offsets[i - 1] + layer_sizes[i];
    }
    
    /* Calculate memory requirements.  Layout (v4):
     * [voltages][state][energy][weights][biases][input][output][rec] */
    size_t voltages_size = net->total_neurons * sizeof(float);
    size_t state_size    = net->total_neurons * sizeof(float);
    size_t prev_state_size = net->total_neurons * sizeof(float);
    size_t energy_size   = net->total_neurons * sizeof(float);
    size_t weights_size = net->total_weights * sizeof(float);
    size_t biases_size = net->total_biases * sizeof(float);
    /* Phase E3 (sharding): the input buffer must hold the widest layer,
     * because a slice A:B with A > 1 takes its input from layer A-1. */
    size_t max_layer = layer_sizes[0];
    for (uint8_t i = 1; i < layer_count; i++)
        if (layer_sizes[i] > max_layer) max_layer = layer_sizes[i];
    size_t input_size = max_layer * sizeof(float);
    /* Phase E3: the output buffer must also hold the widest layer, so
     * that a slice A:B can emit any intermediate layer, not just the
     * final one. */
    size_t output_size = max_layer * sizeof(float);
    
    net->memory_block_size = voltages_size + state_size + prev_state_size +
                             energy_size + weights_size + biases_size +
                             input_size + output_size;
    
    /* Allocate contiguous memory block */
    net->memory_block = aligned_malloc(net->memory_block_size, SIMD_ALIGNMENT);
    if (!net->memory_block) {
        errno = ENOMEM;
        return -1;
    }
    
    /* Set up pointers into the memory block */
    char *ptr = net->memory_block;
    net->voltages = (float *)ptr;
    ptr += voltages_size;
    net->state = (float *)ptr;
    ptr += state_size;
    net->prev_state = (float *)ptr;
    ptr += prev_state_size;
    net->energy = (float *)ptr;
    ptr += energy_size;
    net->weights = (float *)ptr;
    ptr += weights_size;
    net->biases = (float *)ptr;
    ptr += biases_size;
    net->input_buffer = (float *)ptr;
    ptr += input_size;
    net->output_buffer = (float *)ptr;
    net->rec_weights = NULL;   /* no recurrence declared yet */
    net->total_rec_weights = 0;
    net->rec_src = -1;
    net->rec_dst = -1;
    net->slice_first = 0;
    net->slice_last = 0;
    memset(net->memory_block, 0, net->memory_block_size);
    net->initialized = true;
    return 0;
}

/* Build locally: validation/allocation failure preserves the active model.
 * Callers must zero-initialize a network before its first use. */
int network_init(CompactNeuralNetwork *current, uint8_t layer_count,
                 const uint16_t *layer_sizes)
{
    if (!current) { errno = EINVAL; return -1; }
    CompactNeuralNetwork fresh = {0};
    if (network_allocate(&fresh, layer_count, layer_sizes) != 0)
        return -1;
    CompactNeuralNetwork *net = &fresh;
    
    /* Initialize voltages to reset potential */
    for (size_t i = 0; i < net->total_neurons; i++) {
        net->voltages[i] = net->topology.reset_potential;
    }
    
    /* Initialize weights with small random values */
    for (size_t i = 0; i < net->total_weights; i++) {
        /* Simple deterministic pseudo-random initialization */
        uint32_t seed = (uint32_t)i * 2654435761U; /* Knuth's multiplicative constant */
        float random = (float)(seed & 0x007FFFFF) / (float)0x007FFFFF;
        net->weights[i] = random * 0.4f - 0.2f; /* Range: [-0.2, 0.2] */
    }
    
    /* Initialize biases to zero */
    for (size_t i = 0; i < net->total_biases; i++) {
        net->biases[i] = 0.0f;
    }
    
    /* Brain-inspired defaults (v4): leaky state at rest potential,
     * default time constants, unit modulation, no energy budget,
     * probability output mode. */
    net->tau = DEFAULT_TAU;
    net->dt = DEFAULT_DT;
    net->last_input_sec = 0;
    net->last_input_nsec = 0;
    for (uint8_t i = 0; i < MAX_LAYERS; i++)
        net->modulation[i] = 1.0f;
    net->energy_budget = 0.0;      /* 0 = fatigue disabled */
    net->rate_mode = false;
    net->f_max = DEFAULT_F_MAX;
    for (size_t i = 0; i < net->total_neurons; i++)
        net->state[i] = 0.0f;   /* resting baseline: 1st pass == v2 */

    /* Set initialization flag */
    net->initialized = true;
    net->needs_reset = false;
    net->forward_pass_count = 0;
    net->neuron_activations = 0;
    network_reset(net);
    network_free(current);
    *current = fresh;
    return 0;
}

/*****************************************************************************
 *                                                                           *
 *              PHASE 4 — SPARSE TRILLION-PARAMETER MODELS                   *
 *                                                                           *
 *  A dense float32 weight matrix of 10^12 entries would need 4 TB, so     *
 *  sparse models keep the weight matrix LOGICAL: total_weights is the     *
 *  declared parameter count (10^12 and beyond), while only nnz non-zero   *
 *  entries are materialized as (index, value) pairs.  Layer sizes are     *
 *  32-bit (wide_sizes[]), so e.g. 1000000,1000000,1000 declares exactly   *
 *  10^12 weights.  The .nn file format is version 3 for these models.     *
 *                                                                           *
 *****************************************************************************/

static int sparse_cmp(const void *a, const void *b)
{
    uint64_t ia = ((const SparseWeight *)a)->index;
    uint64_t ib = ((const SparseWeight *)b)->index;
    return ia < ib ? -1 : ia > ib ? 1 : 0;
}

/* Shared topology computation for sparse networks: fills the per-layer
 * offsets and derives the logical totals with overflow checks. */
static int sparse_topology(CompactNeuralNetwork *net,
                           uint8_t layer_count,
                           const uint32_t *layer_sizes)
{
    if (!net || !layer_sizes) { errno = EINVAL; return -1; }
    if (layer_count < 2 || layer_count > MAX_LAYERS) { errno = EINVAL; return -1; }

    for (uint8_t i = 0; i < layer_count; i++) {
        if (layer_sizes[i] == 0 || layer_sizes[i] > MAX_NEURONS_PER_LAYER_WIDE) {
            errno = EINVAL;
            return -1;
        }
    }

    net->topology.layer_count = layer_count;
    net->sparse = true;
    for (uint8_t i = 0; i < layer_count; i++) {
        net->wide_sizes[i] = layer_sizes[i];
        /* Keep the v2 view consistent (clamped) for status printing. */
        net->topology.layer_sizes[i] =
            layer_sizes[i] > MAX_NEURONS_PER_LAYER ? MAX_NEURONS_PER_LAYER
                                                    : (uint16_t)layer_sizes[i];
    }
    net->topology.input_size =
        layer_sizes[0] > MAX_NEURONS_PER_LAYER ? MAX_NEURONS_PER_LAYER
                                               : (uint16_t)layer_sizes[0];
    net->topology.output_size =
        layer_sizes[layer_count - 1] > MAX_NEURONS_PER_LAYER
            ? MAX_NEURONS_PER_LAYER
            : (uint16_t)layer_sizes[layer_count - 1];
    net->topology.reset_potential = RESET_POTENTIAL;

    net->total_neurons = 0;
    net->total_weights = 0;
    net->total_biases = 0;
    for (uint8_t i = 0; i < layer_count; i++) {
        if (net->total_neurons > SIZE_MAX - layer_sizes[i]) {
            errno = EOVERFLOW; return -1;
        }
        net->total_neurons += layer_sizes[i];
    }
    for (uint8_t i = 1; i < layer_count; i++) {
        uint64_t w = (uint64_t)layer_sizes[i] * layer_sizes[i - 1];
        if (net->total_weights > NET_MAX_TOTAL_WEIGHTS_LOGICAL ||
            w > NET_MAX_TOTAL_WEIGHTS_LOGICAL - net->total_weights) {
            errno = EFBIG; return -1;
        }
        net->total_weights += (size_t)w;
        net->total_biases += layer_sizes[i];
    }

    net->layer_offsets[0] = 0;
    for (uint8_t i = 1; i < layer_count; i++)
        net->layer_offsets[i] = net->layer_offsets[i - 1] + layer_sizes[i - 1];
    if (layer_count > 1) {
        net->weight_offsets[0] = 0;
        for (uint8_t i = 1; i < layer_count - 1; i++)
            net->weight_offsets[i] = net->weight_offsets[i - 1] +
                (size_t)layer_sizes[i] * layer_sizes[i - 1];
    }
    net->bias_offsets[0] = 0;
    for (uint8_t i = 1; i < layer_count; i++)
        net->bias_offsets[i] = net->bias_offsets[i - 1] + layer_sizes[i];
    return 0;
}

int network_init_sparse(CompactNeuralNetwork *current, uint8_t layer_count,
                        const uint32_t *layer_sizes, size_t nnz)
{
    if (!current) { errno = EINVAL; return -1; }
    CompactNeuralNetwork fresh = {0};
    CompactNeuralNetwork *net = &fresh;

    if (sparse_topology(net, layer_count, layer_sizes) != 0)
        return -1;

    if (nnz == 0)
        nnz = NET_SPARSE_DEFAULT_NNZ;
    if (nnz > NET_SPARSE_MAX_NNZ || nnz > net->total_weights) {
        errno = EFBIG;
        return -1;
    }

    /* Dense state only: voltages, biases, input/output buffers.  The
     * weight matrix stays logical; nnz entries are materialized. */
    const size_t elem = sizeof(float);
    /* Phase E3: both I/O buffers hold the widest layer, so any slice
     * output fits. */
    uint32_t max_wide = net->wide_sizes[0];
    for (uint8_t i = 1; i < layer_count; i++)
        if (net->wide_sizes[i] > max_wide) max_wide = net->wide_sizes[i];
    size_t mem_size = net->total_neurons * elem      /* voltages */
                    + net->total_neurons * elem      /* state */
                    + net->total_neurons * elem      /* prev_state */
                    + net->total_neurons * elem      /* energy */
                    + net->total_biases * elem
                    + (size_t)max_wide * elem        /* input buffer */
                    + (size_t)max_wide * elem;       /* output buffer */
    if (net->total_neurons > SIZE_MAX / elem ||
        net->total_biases > SIZE_MAX / elem) { errno = EOVERFLOW; return -1; }

    net->memory_block = aligned_malloc(mem_size, SIMD_ALIGNMENT);
    net->sparse_weights = malloc(nnz * sizeof(SparseWeight));
    if (!net->memory_block || !net->sparse_weights) {
        if (net->memory_block) aligned_free(net->memory_block);
        free(net->sparse_weights);
        net->memory_block = NULL;
        net->sparse_weights = NULL;
        errno = ENOMEM;
        return -1;
    }
    memset(net->memory_block, 0, mem_size);
    net->memory_block_size = mem_size;

    char *ptr = net->memory_block;
    net->voltages = (float *)ptr; ptr += net->total_neurons * elem;
    net->state    = (float *)ptr; ptr += net->total_neurons * elem;
    net->prev_state = (float *)ptr; ptr += net->total_neurons * elem;
    net->energy   = (float *)ptr; ptr += net->total_neurons * elem;
    net->biases  = (float *)ptr; ptr += net->total_biases * elem;
    net->input_buffer  = (float *)ptr; ptr += (size_t)max_wide * elem;
    net->output_buffer = (float *)ptr;
    net->weights = NULL;   /* logical only */

    /* Deterministic pseudo-random non-zero weights, sorted by index. */
    for (size_t k = 0; k < nnz; k++) {
        uint64_t h = (uint64_t)k * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 33; h *= 0xFF51AFD7ED558CCDULL; h ^= h >> 29;
        uint64_t idx = h % (uint64_t)net->total_weights;
        uint32_t seed = (uint32_t)(h >> 32) * 2654435761U;
        float random = (float)(seed & 0x007FFFFF) / (float)0x007FFFFF;
        net->sparse_weights[k].index = idx;
        net->sparse_weights[k].value = random * 0.4f - 0.2f;
    }
    qsort(net->sparse_weights, nnz, sizeof(SparseWeight), sparse_cmp);
    net->nnz = nnz;

    for (size_t i = 0; i < net->total_neurons; i++)
        {
            net->voltages[i] = net->topology.reset_potential;
            net->state[i] = 0.0f;
        }
    net->tau = DEFAULT_TAU;
    net->dt = DEFAULT_DT;
    net->last_input_sec = 0;
    net->last_input_nsec = 0;
    for (uint8_t i = 0; i < MAX_LAYERS; i++)
        net->modulation[i] = 1.0f;
    net->energy_budget = 0.0;
    net->rate_mode = false;
    net->f_max = DEFAULT_F_MAX;
    net->rec_src = -1;
    net->rec_dst = -1;
    net->total_rec_weights = 0;
    net->rec_weights = NULL;
    net->slice_first = 0;
    net->slice_last = 0;

    net->initialized = true;
    net->needs_reset = false;
    net->forward_pass_count = 0;
    net->neuron_activations = 0;
    network_reset(net);
    network_free(current);
    *current = fresh;
    return 0;
}


/*****************************************************************************
 *                                                                           *
 *                        NETWORK OPERATIONS                               *
 *                                                                           *
 *****************************************************************************/

void network_free(CompactNeuralNetwork *net)
{
    if (!net) return;

    if (net->memory_block) {
        aligned_free(net->memory_block);
        net->memory_block = NULL;
    }
    free(net->sparse_weights);   /* phase 4: sparse (v3) models */
    net->sparse_weights = NULL;
    free(net->rec_weights);      /* v4: top-down recurrent weights */
    net->rec_weights = NULL;

    memset(net, 0, sizeof *net);
}


void network_reset(CompactNeuralNetwork *net)
{
    if (!net || !net->initialized) return;

    /* Reset all neuron voltages and leaky states to resting potential */
    for (size_t i = 0; i < net->total_neurons; i++) {
        net->voltages[i] = net->topology.reset_potential;
        if (net->state)
            net->state[i] = 0.0f;   /* resting baseline */
        if (net->energy)
            net->energy[i] = (float)net->energy_budget;
    }

    /* Reset counters */
    net->forward_pass_count = 0;
    net->neuron_activations = 0;
    net->needs_reset = false;
    memset(net->input_buffer, 0, net_input_size(net) * sizeof(float));
    memset(net->output_buffer, 0, net_output_size(net) * sizeof(float));
    memset(net->voltages, 0, net_input_size(net) * sizeof(float));
    memset(net->voltages + net->layer_offsets[net->topology.layer_count - 1],
           0, net_output_size(net) * sizeof(float));
}


/* energy_gain — local fatigue gain: 1.0 at full budget, fading to 0
 * as the neuron's energy is spent (0 budget = fatigue disabled). */
static double energy_gain(const CompactNeuralNetwork *net, size_t i)
{
    if (net->energy_budget <= 0.0 || net->energy == NULL)
        return 1.0;
    double g = net->energy[i] / net->energy_budget;
    return g < 0.0 ? 0.0 : g > 1.0 ? 1.0 : g;
}

/* energy_spend — each activation costs one unit of energy. */
static void energy_spend(CompactNeuralNetwork *net, size_t i)
{
    if (net->energy_budget <= 0.0 || net->energy == NULL)
        return;
    if (net->energy[i] > 0.0f)
        net->energy[i] -= 1.0f;
}

void network_forward(CompactNeuralNetwork *net)
{
    if (!net || !net->initialized || net->topology.layer_count < 2) {
        return;
    }

    /* Snapshot the previous step's state: recurrent (top-down) weights
     * read it, so the loop stays computable in a single sweep. */
    if (net->state && net->prev_state)
        memcpy(net->prev_state, net->state,
               net->total_neurons * sizeof(float));

    /* Copy input buffer to the first COMPUTED layer's voltages and state
     * (phase E3: with a slice A:B active, that layer is A-1's successor). */
    if (net->input_buffer) {
        size_t in = net_slice_in_size(net);
        size_t in_offset = net->layer_offsets[net_slice_first(net) - 1];
        memcpy(net->voltages + in_offset, net->input_buffer, in * sizeof(float));
        if (net->state)
            memcpy(net->state + in_offset, net->input_buffer, in * sizeof(float));
    }

    /* Leaky decay factor: state = (1 - dt/tau) * state + input */
    double leak = 1.0 - net->dt / net->tau;
    if (!(leak >= 0.0)) leak = 0.0;          /* tau <= dt: no memory */
    if (leak > 1.0) leak = 1.0;

    /* Process each computed layer (phase E3: the slice range when set) */
    for (int layer = net_slice_first(net);
         layer <= net_slice_last(net); layer++) {
        size_t prev_size = net_layer_size(net, layer - 1);
        size_t curr_size = net_layer_size(net, layer);
        size_t prev_offset = net->layer_offsets[layer - 1];
        size_t curr_offset = net->layer_offsets[layer];
        size_t weight_offset = net->weight_offsets[layer - 1];
        size_t bias_offset = net->bias_offsets[layer - 1];
        /* Per-layer neuromodulation gain (1.0 = off). */
        double gain = net->modulation[layer];
        /* Top-down recurrence into this layer, from prev step's state. */
        const float *rec_src_state = NULL;
        size_t rec_src_size = 0;

        if (net->rec_src >= 0 && net->rec_dst == layer
            && net->rec_weights != NULL) {
            rec_src_state = net->prev_state + net->layer_offsets[net->rec_src];
            rec_src_size = net_layer_size(net, net->rec_src);
            /* rec weights are [curr x src], row-major */
        }

        if (net->sparse) {
            /* Sparse (v3) weight matrix: scatter-add the nnz entries of
             * this layer, then leaky-integrate and squash. */
            double *acc = calloc(curr_size, sizeof(double));
            if (!acc) return;   /* keep previous state on OOM */
            for (size_t n = 0; n < curr_size; n++)
                acc[n] = net->biases[bias_offset + n];
            uint64_t lo = weight_offset;
            uint64_t hi = weight_offset + (uint64_t)curr_size * prev_size;
            for (size_t k = 0; k < net->nnz; k++) {
                uint64_t idx = net->sparse_weights[k].index;
                if (idx < lo) continue;
                if (idx >= hi) break;
                uint64_t rel = idx - lo;
                size_t n = (size_t)(rel / prev_size);
                size_t p = (size_t)(rel % prev_size);
                acc[n] += (double)net->voltages[prev_offset + p]
                        * net->sparse_weights[k].value;
            }
            for (size_t n = 0; n < curr_size; n++) {
                if (rec_src_state != NULL) {
                    double rs = 0;
                    for (size_t p = 0; p < rec_src_size; p++)
                        rs += (double)rec_src_state[p]
                            * net->rec_weights[n * rec_src_size + p];
                    acc[n] += rs;
                }
                float *st = &net->state[curr_offset + n];
                *st = (float)(leak * *st + acc[n]);
                double eg = energy_gain(net, curr_offset + n);
                double e = exp(-fabs(*st * gain * eg));
                net->voltages[curr_offset + n] = (float)(*st * gain * eg >= 0
                    ? 1.0 / (1.0 + e) : e / (1.0 + e));
                energy_spend(net, curr_offset + n);
                net->neuron_activations++;
            }
            free(acc);
            continue;
        }

        /* Process each neuron in current layer (dense path) */
        for (size_t n = 0; n < curr_size; n++) {
            double sum = net->biases[bias_offset + n];
            float *w = net->weights + weight_offset + n * prev_size;
            float *v = net->voltages + prev_offset;

            for (size_t p = 0; p < prev_size; p++) {
                sum += (double)v[p] * w[p];
            }
            /* Top-down recurrence, one step delayed. */
            if (rec_src_state != NULL) {
                for (size_t p = 0; p < rec_src_size; p++)
                    sum += (double)rec_src_state[p]
                         * net->rec_weights[n * rec_src_size + p];
            }
            /* Leaky integration into the hidden state. */
            float *st = &net->state[curr_offset + n];
            *st = (float)(leak * *st + sum);
            /* Squash with the layer gain and the local energy gain. */
            double eg = energy_gain(net, curr_offset + n);
            double x = *st * gain * eg;
            double e = exp(-fabs(x));
            net->voltages[curr_offset + n] = (float)(x >= 0
                ? 1.0 / (1.0 + e) : e / (1.0 + e));
            energy_spend(net, curr_offset + n);
            net->neuron_activations++;
        }
    }

    /* Copy the last COMPUTED layer to the output buffer; in rate mode the
     * probability becomes a firing frequency f = f_max * sigmoid(state). */
    if (net->output_buffer) {
        size_t out_offset = net->layer_offsets[net_slice_last(net)];
        size_t n_out = net_slice_out_size(net);
        if (net->rate_mode) {
            for (size_t i = 0; i < n_out; i++)
                net->output_buffer[i] =
                    (float)(net->f_max * net->voltages[out_offset + i]);
        } else {
            memcpy(net->output_buffer, net->voltages + out_offset,
                   n_out * sizeof(float));
        }
    }

    net->forward_pass_count++;
}


/*****************************************************************************
 *                                                                           *
 *                     CONFIGURATION PARSING                                *
 *                                                                           *
 *****************************************************************************/

int parse_config_string(const char *config_str,
                       uint16_t *layer_sizes,
                       int max_layers)
{
    if (!config_str || !layer_sizes || max_layers < 2 || max_layers > MAX_LAYERS) {
        errno = EINVAL;
        return -1;
    }
    
    const char *ptr = config_str;
    int count = 0;
    
    /* Parse comma or space separated values */
    while (*ptr != '\0') {
        /* Skip separators */
        while (isspace((unsigned char)*ptr) || *ptr == ',') ptr++;
        if (*ptr == '\0') break;
        if (count == max_layers) { errno = EINVAL; return -1; }
        
        /* Parse integer */
        errno = 0;
        char *endptr;
        long value = strtol(ptr, &endptr, 10);
        
        if (ptr == endptr || errno == ERANGE ||
            (*endptr && *endptr != ',' && !isspace((unsigned char)*endptr))) {
            /* No digit found or out of range */
            errno = EINVAL;
            return -1;
        }
        
        /* Validate range */
        if (value < 1 || value > MAX_NEURONS_PER_LAYER) {
            errno = EINVAL;
            return -1;
        }
        
        layer_sizes[count++] = (uint16_t)value;
        ptr = endptr;
    }
    
    /* Must have at least 2 layers */
    if (count < 2) {
        errno = EINVAL;
        return -1;
    }

    return count;
}

/* Phase 4: 32-bit variant for sparse models.  Values up to
 * MAX_NEURONS_PER_LAYER_WIDE (10^6) are accepted; the caller decides
 * between the dense (v2) and sparse (v3) initializer. */
int parse_config_string_wide(const char *config_str,
                             uint32_t *layer_sizes,
                             int max_layers)
{
    if (!config_str || !layer_sizes || max_layers < 2 || max_layers > MAX_LAYERS) {
        errno = EINVAL;
        return -1;
    }

    const char *ptr = config_str;
    int count = 0;

    while (*ptr != '\0') {
        while (isspace((unsigned char)*ptr) || *ptr == ',') ptr++;
        if (*ptr == '\0') break;
        if (count == max_layers) { errno = EINVAL; return -1; }

        errno = 0;
        char *endptr;
        long long value = strtoll(ptr, &endptr, 10);

        if (ptr == endptr || errno == ERANGE ||
            (*endptr && *endptr != ',' && !isspace((unsigned char)*endptr))) {
            errno = EINVAL;
            return -1;
        }
        if (value < 1 || value > (long long)MAX_NEURONS_PER_LAYER_WIDE) {
            errno = EINVAL;
            return -1;
        }

        layer_sizes[count++] = (uint32_t)value;
        ptr = endptr;
    }

    if (count < 2) {
        errno = EINVAL;
        return -1;
    }

    return count;
}


bool parse_input_string(CompactNeuralNetwork *net,
                       const char *input_str)
{
    if (!net || !net->initialized || !input_str) {
        errno = EINVAL;
        return false;
    }
    
    const char *ptr = input_str;
    size_t idx = 0;
    /* Phase 4: sparse models can declare a huge input layer; a 256 KB
     * stack array would overflow, so allocate the exact input size.
     * Phase E3: with a slice A:B active the expected width is the size
     * of layer A-1 (validated against the buffer capacity by the
     * `slice` command itself). */
    size_t in_size = net_slice_in_size(net);
    float *values = malloc(in_size * sizeof(float));
    if (!values) { errno = ENOMEM; return false; }

    /* Parse comma or space separated values */
    while (*ptr != '\0') {
        /* Skip separators */
        while (*ptr == ',' || isspace((unsigned char)*ptr)) ptr++;
        if (*ptr == '\0') break;
        if (idx == in_size) { free(values); errno = EINVAL; return false; }
        
        /* Parse float */
        errno = 0;
        char *endptr;
        float val = strtof(ptr, &endptr);
        
        if (ptr == endptr || errno == ERANGE || !isfinite(val) ||
            (*endptr && *endptr != ',' && !isspace((unsigned char)*endptr))) {
            /* Invalid number - fail parsing (E6 fuzz found the leak:
             * this path returned without freeing VALUES). */
            free(values);
            errno = EINVAL;
            return false;
        }
        
        values[idx++] = val;
        ptr = endptr;
    }
    
    /* Only execute forward pass if we got all required inputs */
    if (idx == in_size) {
        struct timespec ts;

        memcpy(net->input_buffer, values, idx * sizeof(float));
        free(values);
        /* Timestamp the input (monotonic clock). */
        if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
            net->last_input_sec = (int64_t)ts.tv_sec;
            net->last_input_nsec = (int64_t)ts.tv_nsec;
        }
        network_forward(net);
        return true;
    }

    free(values);
    errno = EINVAL;
    return false;
}


/*****************************************************************************
 *                                                                           *
 *                      FILE PERSISTENCE                                    *
 *                                                                           *
 *****************************************************************************/

static bool network_save_fd(const CompactNeuralNetwork *net, int fd)
{
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        int error = errno;
        close(fd);
        errno = error;
        return false;
    }

    /* --- File header: magic number and format version --- */
    uint32_t magic   = NET_FILE_MAGIC;
    uint16_t version = net->sparse ? NET_FILE_VERSION_SPARSE
                       : net->has_train_info ? NET_FILE_VERSION_TRAINED
                                             : NET_FILE_VERSION_BIO;
    if (fwrite(&magic,   sizeof(magic),   1, fp) != 1) { fclose(fp); return false; }
    if (fwrite(&version, sizeof(version), 1, fp) != 1) { fclose(fp); return false; }

    /* Phase 4: sparse (v3) files serialize the 32-bit topology plus
     * the nnz materialized weight entries instead of the dense matrix. */
    if (net->sparse) {
        NetworkTopologyV3 topo3 = {0};
        topo3.layer_count = net->topology.layer_count;
        for (uint8_t i = 0; i < topo3.layer_count; i++)
            topo3.layer_sizes[i] = net->wide_sizes[i];
        topo3.input_size  = net->wide_sizes[0];
        topo3.output_size = net->wide_sizes[topo3.layer_count - 1];
        topo3.reset_potential = net->topology.reset_potential;
        if (fwrite(&topo3, sizeof(topo3), 1, fp) != 1) { fclose(fp); return false; }
        if (fwrite(&net->total_neurons, sizeof(size_t), 1, fp) != 1 ||
            fwrite(&net->total_weights, sizeof(size_t), 1, fp) != 1 ||
            fwrite(&net->total_biases,  sizeof(size_t), 1, fp) != 1 ||
            fwrite(&net->nnz,           sizeof(size_t), 1, fp) != 1) {
            fclose(fp); return false;
        }
        if (fwrite(net->layer_offsets, sizeof(size_t),
                   topo3.layer_count, fp) != topo3.layer_count ||
            fwrite(net->weight_offsets, sizeof(size_t),
                   topo3.layer_count - 1, fp) != (size_t)(topo3.layer_count - 1) ||
            fwrite(net->bias_offsets, sizeof(size_t),
                   topo3.layer_count, fp) != topo3.layer_count ||
            fwrite(net->sparse_weights, sizeof(SparseWeight),
                   net->nnz, fp) != net->nnz ||
            fwrite(net->voltages, sizeof(float), net->total_neurons, fp) !=
                net->total_neurons ||
            fwrite(net->biases, sizeof(float), net->total_biases, fp) !=
                net->total_biases) {
            fclose(fp); return false;
        }
        if (fflush(fp) != 0 || fsync(fileno(fp)) != 0) {
            int error = errno;
            fclose(fp);
            errno = error;
            return false;
        }
        return fclose(fp) == 0;
    }

    /* Write topology */
    if (fwrite(&net->topology, sizeof(NetworkTopology), 1, fp) != 1) {
        fclose(fp); return false;
    }
    
    /* Write counts */
    if (fwrite(&net->total_neurons, sizeof(size_t), 1, fp) != 1) {
        fclose(fp); return false;
    }
    if (fwrite(&net->total_weights, sizeof(size_t), 1, fp) != 1) {
        fclose(fp); return false;
    }
    if (fwrite(&net->total_biases, sizeof(size_t), 1, fp) != 1) {
        fclose(fp); return false;
    }
    
    /* Write offsets */
    if (fwrite(net->layer_offsets, sizeof(size_t),
               net->topology.layer_count, fp) != net->topology.layer_count) {
        fclose(fp); return false;
    }
    
    if (net->topology.layer_count > 1) {
        if (fwrite(net->weight_offsets, sizeof(size_t),
                   net->topology.layer_count - 1, fp) !=
            (size_t)(net->topology.layer_count - 1)) {
            fclose(fp); return false;
        }
    }
    
    if (fwrite(net->bias_offsets, sizeof(size_t),
               net->topology.layer_count, fp) != net->topology.layer_count) {
        fclose(fp); return false;
    }
    
    /* Write data arrays */
    if (fwrite(net->voltages, sizeof(float), net->total_neurons, fp) !=
        net->total_neurons) {
        fclose(fp); return false;
    }
    
    if (fwrite(net->weights, sizeof(float), net->total_weights, fp) !=
        net->total_weights) {
        fclose(fp); return false;
    }
    
    if (fwrite(net->biases, sizeof(float), net->total_biases, fp) !=
        net->total_biases) {
        fclose(fp); return false;
    }

    /* v4 extra block: brain-inspired dynamic state (appended after the
     * v2 payload; v2 readers stop at biases, v4 readers get all). */
    if (fwrite(net->state, sizeof(float), net->total_neurons, fp) !=
        net->total_neurons ||
        fwrite(net->energy, sizeof(float), net->total_neurons, fp) !=
        net->total_neurons ||
        fwrite(&net->tau, sizeof(double), 1, fp) != 1 ||
        fwrite(&net->dt, sizeof(double), 1, fp) != 1 ||
        fwrite(&net->last_input_sec, sizeof(int64_t), 1, fp) != 1 ||
        fwrite(&net->last_input_nsec, sizeof(int64_t), 1, fp) != 1 ||
        fwrite(net->modulation, sizeof(float), MAX_LAYERS, fp) != MAX_LAYERS ||
        fwrite(&net->energy_budget, sizeof(double), 1, fp) != 1 ||
        fwrite(&net->rate_mode, sizeof(bool), 1, fp) != 1 ||
        fwrite(&net->f_max, sizeof(double), 1, fp) != 1 ||
        fwrite(&net->rec_src, sizeof(int32_t), 1, fp) != 1 ||
        fwrite(&net->rec_dst, sizeof(int32_t), 1, fp) != 1 ||
        fwrite(&net->total_rec_weights, sizeof(size_t), 1, fp) != 1) {
        fclose(fp); return false;
    }
    if (net->total_rec_weights > 0 &&
        fwrite(net->rec_weights, sizeof(float), net->total_rec_weights, fp)
            != net->total_rec_weights) {
        fclose(fp); return false;
    }

    /* v5 trailer: training metadata (only for dense trained models) */
    if (version == NET_FILE_VERSION_TRAINED) {
        NetTrainTrailer tr = {0};

        tr.magic = NET_TRAIN_MAGIC;
        tr.version = NET_TRAIN_VERSION;
        tr.learning_rate = net->train_lr;
        tr.epochs = net->train_epochs;
        tr.final_loss = net->train_loss;
        tr.trained_at = net->train_at;
        if (fwrite(&tr, sizeof tr, 1, fp) != 1) { fclose(fp); return false; }
    }

    if (fflush(fp) != 0 || fsync(fileno(fp)) != 0) {
        int error = errno;
        fclose(fp);
        errno = error;
        return false;
    }
    return fclose(fp) == 0;
}

/* --- Integrity sidecar -------------------------------------------------
 * The .nn format is frozen (the GNU-Linux module and existing model
 * files depend on its layout), so authenticity is enforced with a
 * sidecar seal: network_save() writes <file>.sha256 (hex SHA-256 of
 * the whole file, mode 0600, published atomically), and network_load()
 * verifies it when present, in constant time.  A missing sidecar means
 * a legacy file and loads as before; file permissions (0640, owner
 * only) are the second line of defense against rewriting the model
 * or its seal. */
static bool
nn_hash_fd(int fd, uint8_t out[SHA256_DIGEST_SIZE])
{
    Sha256 c;
    uint8_t buf[65536];
    ssize_t r;
    sha256_init(&c);
    while ((r = read(fd, buf, sizeof buf)) > 0)
        sha256_update(&c, buf, (size_t)r);
    if (r < 0)
        return false;
    sha256_final(&c, out);
    return true;
}


static bool
nn_hmac_fd(int fd, const uint8_t key[SHA256_DIGEST_SIZE],
           uint8_t out[SHA256_DIGEST_SIZE])
{
    HmacSha256 h;
    uint8_t buf[65536];
    ssize_t r;
    hmac_sha256_init(&h, key, SHA256_DIGEST_SIZE);
    while ((r = read(fd, buf, sizeof buf)) > 0)
        hmac_sha256_update(&h, buf, (size_t)r);
    if (r < 0)
        return false;
    hmac_sha256_final(&h, out);
    return true;
}

static bool
nn_sidecar_path(const char *filename, char *out, size_t cap)
{
    size_t l = strlen(filename);
    if (l > cap - 8) return false;
    snprintf(out, cap, "%s.sha256", filename);
    return true;
}

static bool
nn_write_sidecar(const char *filename)
{
    char path[4096 + 8];
    char tmp[4096 + 24];
    uint8_t digest[SHA256_DIGEST_SIZE];
    char hex[5 + SHA256_DIGEST_SIZE * 2 + 2];

    if (!nn_sidecar_path(filename, path, sizeof path))
        return false;
    uint8_t key[SHA256_DIGEST_SIZE];
    bool keyed = nn_load_key(key);
    int fd = open(filename, O_RDONLY | O_NOFOLLOW);
    if (fd < 0)
        return false;
    bool ok;
    size_t hexlen;
    if (keyed)
      {
        ok = nn_hmac_fd(fd, key, digest);
        memcpy(hex, "hmac:", 5);
        hexlen = 5 + SHA256_DIGEST_SIZE * 2 + 1;
      }
    else
      {
        ok = nn_hash_fd(fd, digest);
        hexlen = SHA256_DIGEST_SIZE * 2 + 1;
      }
    close(fd);
    if (!ok)
        return false;
    for (unsigned i = 0; i < SHA256_DIGEST_SIZE; i++)
        snprintf(hex + (keyed ? 5 : 0) + i * 2, 3, "%02x", digest[i]);
    hex[hexlen - 1] = '\n';

    snprintf(tmp, sizeof tmp, "%s.tmp.XXXXXX", path);
    int tfd = mkstemp(tmp);
    if (tfd < 0)
        return false;
    fchmod(tfd, 0600);
    ok = write(tfd, hex, hexlen) == (ssize_t)hexlen;
    if (ok)
        ok = rename(tmp, path) == 0;
    if (!ok)
        unlink(tmp);
    close(tfd);
    return ok;
}

/* Verify the sidecar seal of FILENAME.  Returns true when no sidecar
 * exists (legacy file), false on mismatch or I/O error. */
static bool
nn_verify_sidecar(const char *filename)
{
    char path[4096 + 8];
    char hex[5 + SHA256_DIGEST_SIZE * 2 + 2];
    uint8_t digest[SHA256_DIGEST_SIZE], stored[SHA256_DIGEST_SIZE];
    uint8_t key[SHA256_DIGEST_SIZE];

    if (!nn_sidecar_path(filename, path, sizeof path))
        return false;
    int sfd = open(path, O_RDONLY | O_NOFOLLOW);
    if (sfd < 0)
        return errno == ENOENT;   /* no seal: legacy file */
    ssize_t r = read(sfd, hex, sizeof hex - 1);
    close(sfd);
    if (r <= 0)
        return false;
    hex[r] = '\0';
    /* keyed seal? */
    bool keyed = (strncmp(hex, "hmac:", 5) == 0);
    if (keyed && r != 5 + (ssize_t)(SHA256_DIGEST_SIZE * 2) + 1)
        return false;
    if (!keyed && r != (ssize_t)(SHA256_DIGEST_SIZE * 2) + 1)
        return false;
    bool have_key = nn_load_key(key);
    if (keyed && !have_key)
        return false;   /* sealed with a key we do not have: fail closed */
    const char *hexp = keyed ? hex + 5 : hex;
    for (unsigned i = 0; i < SHA256_DIGEST_SIZE; i++)
    {
        char hi = hexp[i * 2], lo = hexp[i * 2 + 1];
        int h, l;
        if (hi >= '0' && hi <= '9') h = hi - '0';
        else if (hi >= 'a' && hi <= 'f') h = hi - 'a' + 10;
        else return false;
        if (lo >= '0' && lo <= '9') l = lo - '0';
        else if (lo >= 'a' && lo <= 'f') l = lo - 'a' + 10;
        else return false;
        stored[i] = (uint8_t)((h << 4) | l);
    }
    int fd = open(filename, O_RDONLY | O_NOFOLLOW);
    if (fd < 0)
        return false;
    bool ok = keyed ? nn_hmac_fd(fd, key, digest) : nn_hash_fd(fd, digest);
    close(fd);
    if (!ok)
        return false;
    /* constant-time compare */
    volatile uint8_t d = 0;
    for (unsigned i = 0; i < SHA256_DIGEST_SIZE; i++)
        d |= digest[i] ^ stored[i];
    return d == 0;
}

bool network_save(const CompactNeuralNetwork *net, const char *filename)
{
    if (!net || !net->initialized || !filename || !*filename) {
        errno = EINVAL;
        return false;
    }
    /* Never replace devices, symlinks or other special files. Publish a
     * complete private model with rename, leaving an old model on failure. */
    struct stat st;
    if (lstat(filename, &st) == 0) {
        if (!S_ISREG(st.st_mode)) { errno = EINVAL; return false; }
    } else if (errno != ENOENT) {
        return false;
    }
    size_t length = strlen(filename);
    if (length > SIZE_MAX - 12) { errno = ENAMETOOLONG; return false; }
    char *temporary = malloc(length + 12);
    if (!temporary) { errno = ENOMEM; return false; }
    snprintf(temporary, length + 12, "%s.tmp.XXXXXX", filename);
    int fd = mkstemp(temporary);
    if (fd < 0) { free(temporary); return false; }
    bool ok = network_save_fd(net, fd);
    if (ok) ok = rename(temporary, filename) == 0;
    if (ok) (void)nn_write_sidecar(filename);  /* best effort seal */
    int error = errno;
    if (!ok) unlink(temporary);
    free(temporary);
    errno = error;
    return ok;
}


/* Phase 4: load a sparse (v3) model file.  Takes ownership of FP and
 * FILE_STAT on both success and failure.  Same transactional contract
 * as the v2 loader: *net is only replaced once everything validated. */
static bool network_load_v3(CompactNeuralNetwork *net, FILE *fp,
                            const struct stat *file_stat,
                            const char *filename)
{
    NetworkTopologyV3 topo3 = {0};
    SparseWeight *entries = NULL;
    void *block = NULL;

    if (fread(&topo3, sizeof(topo3), 1, fp) != 1) goto fail;

    if (topo3.layer_count < 2 || topo3.layer_count > MAX_LAYERS ||
        !isfinite(topo3.reset_potential)) {
        errno = EINVAL;
        goto fail;
    }

    size_t total_neurons = 0, total_weights = 0, total_biases = 0;
    for (uint8_t i = 0; i < topo3.layer_count; i++) {
        uint32_t s = topo3.layer_sizes[i];
        if (s == 0 || s > MAX_NEURONS_PER_LAYER_WIDE) {
            errno = EINVAL;
            goto fail;
        }
        if (total_neurons > SIZE_MAX - s) { errno = EOVERFLOW; goto fail; }
        total_neurons += s;
    }
    if (topo3.input_size != topo3.layer_sizes[0] ||
        topo3.output_size != topo3.layer_sizes[topo3.layer_count - 1]) {
        errno = EINVAL;
        goto fail;
    }
    for (uint8_t i = 1; i < topo3.layer_count; i++) {
        uint64_t w = (uint64_t)topo3.layer_sizes[i] * topo3.layer_sizes[i - 1];
        if (w > NET_MAX_TOTAL_WEIGHTS_LOGICAL - total_weights) {
            errno = EFBIG;
            goto fail;
        }
        total_weights += (size_t)w;
        total_biases  += topo3.layer_sizes[i];
    }

    size_t f_neurons = 0, f_weights = 0, f_biases = 0, nnz = 0;
    if (fread(&f_neurons, sizeof(size_t), 1, fp) != 1) goto fail;
    if (fread(&f_weights, sizeof(size_t), 1, fp) != 1) goto fail;
    if (fread(&f_biases,  sizeof(size_t), 1, fp) != 1) goto fail;
    if (fread(&nnz,       sizeof(size_t), 1, fp) != 1) goto fail;

    if (f_neurons != total_neurons || f_weights != total_weights ||
        f_biases != total_biases) {
        errno = EINVAL;
        goto fail;
    }
    if (nnz > NET_SPARSE_MAX_NNZ || nnz > total_weights) {
        errno = EFBIG;
        goto fail;
    }

    size_t layer_offsets [MAX_LAYERS] = {0};
    size_t weight_offsets[MAX_LAYERS - 1] = {0};
    size_t bias_offsets  [MAX_LAYERS] = {0};
    if (fread(layer_offsets, sizeof(size_t),
              topo3.layer_count, fp) != topo3.layer_count) goto fail;
    if (fread(weight_offsets, sizeof(size_t),
              topo3.layer_count - 1, fp) != (size_t)(topo3.layer_count - 1))
        goto fail;
    if (fread(bias_offsets, sizeof(size_t),
              topo3.layer_count, fp) != topo3.layer_count) goto fail;

    size_t expected_layer = 0, expected_bias = 0, expected_weight = 0;
    for (uint8_t i = 0; i < topo3.layer_count; i++) {
        if (layer_offsets[i] != expected_layer ||
            bias_offsets[i] != expected_bias) {
            errno = EINVAL;
            goto fail;
        }
        expected_layer += topo3.layer_sizes[i];
        if (i + 1 < topo3.layer_count) {
            if (weight_offsets[i] != expected_weight) {
                errno = EINVAL;
                goto fail;
            }
            expected_weight += (size_t)topo3.layer_sizes[i]
                             * topo3.layer_sizes[i + 1];
            expected_bias += topo3.layer_sizes[i + 1];
        }
    }

    const size_t elem = sizeof(float);
    if (total_neurons > SIZE_MAX / elem || total_biases > SIZE_MAX / elem ||
        nnz > SIZE_MAX / sizeof(SparseWeight)) {
        errno = EOVERFLOW;
        goto fail;
    }
    /* Phase E3: both I/O buffers hold the widest layer (any slice fits). */
    uint32_t max_wide = topo3.layer_sizes[0];
    for (uint8_t i = 1; i < topo3.layer_count; i++)
        if (topo3.layer_sizes[i] > max_wide) max_wide = topo3.layer_sizes[i];
    size_t mem_size = total_neurons * elem          /* voltages */
                    + total_neurons * elem          /* state */
                    + total_neurons * elem          /* prev_state */
                    + total_neurons * elem          /* energy */
                    + total_biases * elem
                    + (size_t)max_wide * elem       /* input buffer */
                    + (size_t)max_wide * elem;      /* output buffer */

    off_t position = ftello(fp);
    size_t payload = nnz * sizeof(SparseWeight)
                   + (total_neurons + total_biases) * elem;
    if (position < 0 || file_stat->st_size < position ||
        (uintmax_t)(file_stat->st_size - position) != payload) {
        errno = EINVAL;
        goto fail;
    }

    block = aligned_malloc(mem_size, SIMD_ALIGNMENT);
    entries = malloc(nnz ? nnz * sizeof(SparseWeight) : 1);
    if (!block || !entries) {
        errno = ENOMEM;
        goto fail_block;
    }

    if (fread(entries, sizeof(SparseWeight), nnz, fp) != nnz)
        goto fail_block;
    /* Entries must be sorted and in range; duplicates are harmless
     * (they just add up), out-of-range indices are not. */
    for (size_t k = 0; k < nnz; k++) {
        if (!isfinite(entries[k].value) ||
            entries[k].index >= (uint64_t)total_weights ||
            (k > 0 && entries[k].index < entries[k - 1].index)) {
            errno = EINVAL;
            goto fail_block;
        }
    }

    char  *p     = (char *)block;
    float *volt  = (float *)p; p += total_neurons * elem;
    float *st    = (float *)p; p += total_neurons * elem;
    float *pst   = (float *)p; p += total_neurons * elem;
    float *eny   = (float *)p; p += total_neurons * elem;
    float *bs    = (float *)p; p += total_biases  * elem;
    float *inb   = (float *)p; p += (size_t)max_wide * elem;
    float *outb  = (float *)p;

    if (fread(volt, elem, total_neurons, fp) != total_neurons) goto fail_block;
    if (fread(bs,   elem, total_biases,  fp) != total_biases ) goto fail_block;
    for (size_t i = 0; i < total_neurons; i++)
        if (!isfinite(volt[i])) { errno = EINVAL; goto fail_block; }
    for (size_t i = 0; i < total_biases; i++)
        if (!isfinite(bs[i])) { errno = EINVAL; goto fail_block; }

    if (fgetc(fp) != EOF) { errno = EINVAL; goto fail_block; }
    if (ferror(fp)) { errno = EIO; goto fail_block; }
    /* Integrity seal AFTER structural validation (malformed files keep
       their EINVAL) but BEFORE any commit to *net. */
    if (!nn_verify_sidecar(filename)) { errno = EIO; goto fail_block; }
    memcpy(inb, volt, topo3.input_size * elem);
    memcpy(outb, volt + layer_offsets[topo3.layer_count - 1],
           topo3.output_size * elem);
    for (size_t i = 0; i < total_neurons; i++) {
        st[i] = 0.0f;
        pst[i] = 0.0f;
        eny[i] = 0.0f;
    }

    fclose(fp);

    if (net->initialized && net->memory_block)
        aligned_free(net->memory_block);
    free(net->sparse_weights);
    net->sparse_weights = NULL;
    free(net->rec_weights);   /* a previous dense v4 model may have some */
    net->rec_weights = NULL;

    memset(&net->topology, 0, sizeof(net->topology));
    net->topology.layer_count = topo3.layer_count;
    for (uint8_t i = 0; i < topo3.layer_count; i++) {
        net->topology.layer_sizes[i] =
            topo3.layer_sizes[i] > MAX_NEURONS_PER_LAYER
                ? MAX_NEURONS_PER_LAYER : (uint16_t)topo3.layer_sizes[i];
        net->wide_sizes[i] = topo3.layer_sizes[i];
    }
    net->topology.input_size =
        topo3.input_size > MAX_NEURONS_PER_LAYER ? MAX_NEURONS_PER_LAYER
                                                 : (uint16_t)topo3.input_size;
    net->topology.output_size =
        topo3.output_size > MAX_NEURONS_PER_LAYER ? MAX_NEURONS_PER_LAYER
                                                  : (uint16_t)topo3.output_size;
    net->topology.reset_potential = topo3.reset_potential;
    net->sparse = true;
    net->nnz = nnz;
    net->sparse_weights = entries;
    net->total_neurons = total_neurons;
    net->total_weights = total_weights;
    net->total_biases  = total_biases;
    memcpy(net->layer_offsets,  layer_offsets,  sizeof(layer_offsets));
    memcpy(net->weight_offsets, weight_offsets, sizeof(weight_offsets));
    memcpy(net->bias_offsets,   bias_offsets,   sizeof(bias_offsets));
    net->memory_block      = block;
    net->memory_block_size = mem_size;
    net->voltages          = volt;
    net->state             = st;
    net->prev_state        = pst;
    net->energy            = eny;
    net->tau               = DEFAULT_TAU;
    net->dt                = DEFAULT_DT;
    net->last_input_sec    = 0;
    net->last_input_nsec   = 0;
    for (uint8_t i = 0; i < MAX_LAYERS; i++)
        net->modulation[i] = 1.0f;
    net->energy_budget     = 0.0;
    net->rate_mode         = false;
    net->f_max             = DEFAULT_F_MAX;
    net->rec_weights       = NULL;
    net->rec_src           = -1;
    net->rec_dst           = -1;
    net->total_rec_weights = 0;
    net->weights           = NULL;
    net->biases            = bs;
    net->input_buffer      = inb;
    net->output_buffer     = outb;
    net->slice_first        = 0;
    net->slice_last         = 0;
    net->initialized        = true;
    net->needs_reset        = false;
    net->forward_pass_count = 0;
    net->neuron_activations = 0;
    return true;

fail_block:
    aligned_free(block);
    free(entries);
fail:
    {
        int error = feof(fp) ? EINVAL : (ferror(fp) ? EIO : errno);
        fclose(fp);
        errno = error;
    }
    return false;
}

bool network_load(CompactNeuralNetwork *net, const char *filename)
{
    if (!net || !filename) {
        errno = EINVAL;
        return false;
    }

    int fd = open(filename, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat file_stat;
    if (fstat(fd, &file_stat) != 0) {
        int error = errno;
        close(fd);
        errno = error;
        return false;
    }
    if (!S_ISREG(file_stat.st_mode)) { close(fd); errno = EINVAL; return false; }
    FILE *fp = fdopen(fd, "rb");
    if (!fp) { int error = errno; close(fd); errno = error; return false; }

    /* Load as a transaction: read everything into LOCAL variables, validate
     * each field, and only commit the result to *net as the very last step.
     * A half-loaded or inconsistent network must never become visible. */
    uint32_t         magic   = 0;
    uint16_t         version = 0;
    NetworkTopology  topo = {0};
    void            *block   = NULL;

    /* ---- 1. File header ---- */
    if (fread(&magic,   sizeof(magic),   1, fp) != 1) goto fail;
    if (fread(&version, sizeof(version), 1, fp) != 1) goto fail;
    if (magic != NET_FILE_MAGIC) {
        errno = EINVAL;
        goto fail;
    }
    /* Phase 4: v3 files are sparse models and take a dedicated loader
     * (which assumes ownership of FP on both paths). */
    if (version == NET_FILE_VERSION_SPARSE)
        return network_load_v3(net, fp, &file_stat, filename);
    if (version != NET_FILE_VERSION && version != NET_FILE_VERSION_BIO
        && version != NET_FILE_VERSION_TRAINED) {
        errno = EINVAL;
        goto fail;
    }

    if (fread(&topo, sizeof(topo), 1, fp) != 1) goto fail;

    /* ---- 2. Validate the topology BEFORE using any of it ---- */
    if (topo.layer_count < 2 || topo.layer_count > MAX_LAYERS ||
        !isfinite(topo.reset_potential)) {
        errno = EINVAL;
        goto fail;
    }

    size_t total_neurons = 0;
    for (uint8_t i = 0; i < topo.layer_count; i++) {
        uint16_t s = topo.layer_sizes[i];
        if (s == 0) {   /* >65535 is impossible for uint16_t */
            errno = EINVAL;
            goto fail;
        }
        total_neurons += s;
    }

    if (topo.input_size  != topo.layer_sizes[0] ||
        topo.output_size != topo.layer_sizes[topo.layer_count - 1]) {
        errno = EINVAL;
        goto fail;
    }

    /* Recompute the weight and bias totals from the layer table: a file
     * is never allowed to tell us how large it is, we always derive the
     * sizes ourselves from the topology. */
    size_t total_weights = 0;
    size_t total_biases  = 0;
    for (uint8_t i = 1; i < topo.layer_count; i++) {
        size_t w = (size_t)topo.layer_sizes[i] * topo.layer_sizes[i - 1];
        if (total_weights + w < total_weights) {  /* overflow check */
            errno = EOVERFLOW;
            goto fail;
        }
        total_weights += w;
        total_biases  += topo.layer_sizes[i];
    }

    /* Enforce the global upper limits */
    if (total_neurons > NET_MAX_TOTAL_NEURONS ||
        total_weights > NET_MAX_TOTAL_WEIGHTS ||
        total_biases  > NET_MAX_TOTAL_BIASES) {
        errno = EFBIG;
        goto fail;
    }

    /* ---- 3. Do the counts stored in the file match our own? ---- */
    size_t f_neurons = 0, f_weights = 0, f_biases = 0;
    if (fread(&f_neurons, sizeof(size_t), 1, fp) != 1) goto fail;
    if (fread(&f_weights, sizeof(size_t), 1, fp) != 1) goto fail;
    if (fread(&f_biases,  sizeof(size_t), 1, fp) != 1) goto fail;

    if (f_neurons != total_neurons ||
        f_weights != total_weights ||
        f_biases  != total_biases) {
        errno = EINVAL;
        goto fail;
    }

    /* ---- 4. Read the offset tables into TEMPORARY arrays ---- */
    size_t layer_offsets [MAX_LAYERS] = {0};
    size_t weight_offsets[MAX_LAYERS - 1] = {0};
    size_t bias_offsets  [MAX_LAYERS] = {0};

    if (fread(layer_offsets, sizeof(size_t),
              topo.layer_count, fp) != topo.layer_count) goto fail;

    if (topo.layer_count > 1) {
        if (fread(weight_offsets, sizeof(size_t),
                  topo.layer_count - 1, fp) !=
            (size_t)(topo.layer_count - 1)) goto fail;
    }

    if (fread(bias_offsets, sizeof(size_t),
              topo.layer_count, fp) != topo.layer_count) goto fail;

    /* Compare every offset with the canonical layout, including zero
     * offsets and the final bias sentinel. Monotonicity is insufficient. */
    size_t expected_layer = 0, expected_bias = 0, expected_weight = 0;
    for (uint8_t i = 0; i < topo.layer_count; i++) {
        if (layer_offsets[i] != expected_layer ||
            bias_offsets[i] != expected_bias) {
            errno = EINVAL;
            goto fail;
        }
        expected_layer += topo.layer_sizes[i];
        if (i + 1 < topo.layer_count) {
            if (weight_offsets[i] != expected_weight) {
                errno = EINVAL;
                goto fail;
            }
            expected_weight += (size_t)topo.layer_sizes[i] * topo.layer_sizes[i + 1];
            expected_bias += topo.layer_sizes[i + 1];
        }
    }

    /* ---- 5. Compute the arena size, guarding against overflow ---- */
    const size_t elem = sizeof(float);
    if (total_neurons > SIZE_MAX / elem ||
        total_weights > SIZE_MAX / elem ||
        total_biases  > SIZE_MAX / elem) {
        errno = EOVERFLOW;
        goto fail;
    }

    /* Phase E3: both I/O buffers hold the widest layer (any slice fits). */
    uint32_t max_layer = topo.layer_sizes[0];
    for (uint8_t i = 1; i < topo.layer_count; i++)
        if (topo.layer_sizes[i] > max_layer) max_layer = topo.layer_sizes[i];
    size_t mem_size =
        total_neurons * elem +          /* voltages */
        total_neurons * elem +          /* state */
        total_neurons * elem +          /* prev_state */
        total_neurons * elem +          /* energy */
        total_weights * elem +
        total_biases  * elem +
        (size_t)max_layer * elem +      /* input buffer */
        (size_t)max_layer * elem;       /* output buffer */

    /* Check the payload length before reserving a potentially large arena.
     * fread checks below still handle files changed after this check. */
    off_t position = ftello(fp);
    size_t payload = (total_neurons + total_weights + total_biases) * elem;
    size_t extra = 0;
    if (version == NET_FILE_VERSION_BIO || version == NET_FILE_VERSION_TRAINED) {
        extra = 2 * total_neurons * elem          /* state + energy */
              + 4 * sizeof(double)                 /* tau, dt, energy_budget, f_max */
              + 2 * sizeof(int64_t)                /* last input timestamp */
              + MAX_LAYERS * sizeof(float)         /* modulation */
              + sizeof(bool) + sizeof(int32_t) * 2 + sizeof(size_t);
        /* rec_weights length is only known after reading the header of
         * the extra block; checked again right after reading it. */
        if (version == NET_FILE_VERSION_TRAINED)
            extra += sizeof(NetTrainTrailer);
    }
    if (position < 0 || file_stat.st_size < position ||
        (uintmax_t)(file_stat.st_size - position) < payload + extra) {
        errno = EINVAL;
        goto fail;
    }

    block = aligned_malloc(mem_size, SIMD_ALIGNMENT);
    if (!block) {
        errno = ENOMEM;
        goto fail;
    }

    /* Carve the freshly allocated arena into its five data areas, in
     * exactly the layout documented in neuron.h. */
    char  *p     = (char *)block;
    float *volt  = (float *)p; p += total_neurons * elem;
    float *st    = (float *)p; p += total_neurons * elem;
    float *pst   = (float *)p; p += total_neurons * elem;
    float *eny   = (float *)p; p += total_neurons * elem;
    float *wts   = (float *)p; p += total_weights * elem;
    float *bs    = (float *)p; p += total_biases  * elem;
    float *inb   = (float *)p; p += (size_t)max_layer * elem;
    float *outb  = (float *)p;

    /* ---- 6. Read the data arrays ---- */
    if (fread(volt, elem, total_neurons, fp) != total_neurons) goto fail_block;
    if (fread(wts,  elem, total_weights, fp) != total_weights) goto fail_block;
    if (fread(bs,   elem, total_biases,  fp) != total_biases ) goto fail_block;
    for (size_t i = 0; i < total_neurons; i++)
        if (!isfinite(volt[i])) { errno = EINVAL; goto fail_block; }
    for (size_t i = 0; i < total_weights; i++)
        if (!isfinite(wts[i])) { errno = EINVAL; goto fail_block; }
    for (size_t i = 0; i < total_biases; i++)
        if (!isfinite(bs[i])) { errno = EINVAL; goto fail_block; }

    /* ---- 7. Reject trailing garbage after the declared data ---- */
    /* v4 extra block: leaky state, energy, time constants, timestamp,
     * modulation gains, rate mode and recurrent weights. */
    double tau = DEFAULT_TAU, dt = DEFAULT_DT, energy_budget = 0.0;
    double f_max = DEFAULT_F_MAX;
    int64_t li_sec = 0, li_nsec = 0;
    float modulation[MAX_LAYERS];
    /* read as a raw byte: a hostile file may store any value in the
     * bool slot, so validate it explicitly instead of trusting _Bool */
    unsigned char rate_mode = 0;
    int32_t rec_src = -1, rec_dst = -1;
    size_t total_rec = 0;
    float *rec_w = NULL;

    for (int i = 0; i < MAX_LAYERS; i++)
        modulation[i] = 1.0f;
    if (version == NET_FILE_VERSION_BIO || version == NET_FILE_VERSION_TRAINED) {
        if (fread(st, elem, total_neurons, fp) != total_neurons ||
            fread(eny, elem, total_neurons, fp) != total_neurons ||
            fread(&tau, sizeof(double), 1, fp) != 1 ||
            fread(&dt, sizeof(double), 1, fp) != 1 ||
            fread(&li_sec, sizeof(int64_t), 1, fp) != 1 ||
            fread(&li_nsec, sizeof(int64_t), 1, fp) != 1 ||
            fread(modulation, sizeof(float), MAX_LAYERS, fp) != MAX_LAYERS ||
            fread(&energy_budget, sizeof(double), 1, fp) != 1 ||
            fread(&rate_mode, 1, 1, fp) != 1 ||
            fread(&f_max, sizeof(double), 1, fp) != 1 ||
            fread(&rec_src, sizeof(int32_t), 1, fp) != 1 ||
            fread(&rec_dst, sizeof(int32_t), 1, fp) != 1 ||
            fread(&total_rec, sizeof(size_t), 1, fp) != 1)
            goto fail_block;
        /* validate scalars before trusting them */
        if (!isfinite(tau) || tau <= 0.0 || !isfinite(dt) || dt <= 0.0 ||
            !isfinite(energy_budget) || energy_budget < 0.0 ||
            !isfinite(f_max) || f_max <= 0.0 ||
            rate_mode > 1 ||   /* raw byte from the file: only 0/1 */
            total_rec > NET_MAX_TOTAL_WEIGHTS ||
            (total_rec > 0 && (rec_src < 0 || rec_dst < 0 ||
                               rec_src >= topo.layer_count ||
                               rec_dst >= topo.layer_count ||
                               /* the forward pass indexes rec_weights with
                                * [dst_size * src_size], so the file must
                                * carry exactly that many floats */
                               (uint64_t)total_rec !=
                                   (uint64_t)topo.layer_sizes[rec_dst]
                                   * topo.layer_sizes[rec_src])))
            { errno = EINVAL; goto fail_block; }
        for (size_t i = 0; i < total_neurons; i++)
            if (!isfinite(st[i]) || !isfinite(eny[i])) {
                errno = EINVAL; goto fail_block;
            }
        if (total_rec > 0) {
            rec_w = malloc(total_rec * elem);
            if (!rec_w) { errno = ENOMEM; goto fail_block; }
            if (fread(rec_w, elem, total_rec, fp) != total_rec) {
                free(rec_w); errno = EINVAL; goto fail_block;
            }
            for (size_t i = 0; i < total_rec; i++)
                if (!isfinite(rec_w[i])) {
                    free(rec_w); errno = EINVAL; goto fail_block;
                }
        }
        /* v5: training trailer right after the v4 block, then EOF */
        NetTrainTrailer tr;
        int have_trailer = 0;
        if (version == NET_FILE_VERSION_TRAINED) {
            if (fread(&tr, sizeof tr, 1, fp) != 1 ||
                tr.magic != NET_TRAIN_MAGIC ||
                tr.version != NET_TRAIN_VERSION ||
                !isfinite(tr.learning_rate) || tr.learning_rate < 0.0 ||
                !isfinite(tr.final_loss) || tr.final_loss < 0.0) {
                free(rec_w);
                errno = EINVAL;
                goto fail_block;
            }
            have_trailer = 1;
        }
        /* exact length: no trailing bytes after the v4 block (+trailer) */
        if (fgetc(fp) != EOF) {
            free(rec_w);
            errno = EINVAL;
            goto fail_block;
        }
        /* Commit the training metadata only once every check has passed:
         * a failed load must not mutate the live net's train_* fields. */
        if (have_trailer) {
            net->has_train_info = true;
            net->train_lr = tr.learning_rate;
            net->train_epochs = tr.epochs;
            net->train_loss = tr.final_loss;
            net->train_at = tr.trained_at;
        }
    } else {
        /* v2 file: default dynamics, no training metadata */
        net->has_train_info = false;
        net->train_lr = 0.0;
        net->train_epochs = 0;
        net->train_loss = 0.0;
        net->train_at = 0;
        for (size_t i = 0; i < total_neurons; i++) {
            st[i] = 0.0f;
            eny[i] = 0.0f;
        }
        if (fgetc(fp) != EOF) {
            errno = EINVAL;
            goto fail_block;
        }
    }
    if (ferror(fp)) { free(rec_w); errno = EIO; goto fail_block; }
    /* Integrity seal AFTER structural validation (malformed files keep
       their EINVAL) but BEFORE any commit to *net. */
    if (!nn_verify_sidecar(filename)) { free(rec_w); errno = EIO; goto fail_block; }
    memcpy(inb, volt, topo.input_size * elem);
    memcpy(outb, volt + layer_offsets[topo.layer_count - 1], topo.output_size * elem);
    memcpy(pst, st, total_neurons * elem);

    fclose(fp);
    fp = NULL;

    if (net->initialized && net->memory_block) {
        aligned_free(net->memory_block);
    }
    free(net->sparse_weights);   /* a previous sparse model may have some */
    net->sparse_weights = NULL;
    net->sparse         = false;
    net->nnz            = 0;

    net->topology       = topo;
    net->total_neurons  = total_neurons;
    net->total_weights  = total_weights;
    net->total_biases   = total_biases;

    memcpy(net->layer_offsets,  layer_offsets,  sizeof(layer_offsets));
    memcpy(net->weight_offsets, weight_offsets, sizeof(weight_offsets));
    memcpy(net->bias_offsets,   bias_offsets,   sizeof(bias_offsets));

    net->memory_block      = block;
    net->memory_block_size = mem_size;
    net->voltages          = volt;
    net->state             = st;
    net->prev_state        = pst;
    net->energy            = eny;
    net->weights           = wts;
    net->biases            = bs;
    net->input_buffer      = inb;
    net->output_buffer     = outb;

    net->tau               = tau;
    net->dt                = dt;
    net->last_input_sec    = li_sec;
    net->last_input_nsec   = li_nsec;
    memcpy(net->modulation, modulation, sizeof modulation);
    net->energy_budget     = energy_budget;
    net->rate_mode         = rate_mode != 0;
    net->f_max             = f_max;
    free(net->rec_weights);
    net->rec_weights       = rec_w;
    net->rec_src           = rec_src;
    net->rec_dst           = rec_dst;
    net->total_rec_weights = total_rec;

    net->slice_first        = 0;
    net->slice_last         = 0;
    net->initialized        = true;
    net->needs_reset        = false;
    net->forward_pass_count = 0;
    net->neuron_activations = 0;

    return true;

fail_block:
    aligned_free(block);
fail:
    if (fp) {
        int error = feof(fp) ? EINVAL : (ferror(fp) ? EIO : errno);
        fclose(fp);
        errno = error;
    }
    return false;
}
