/*
 * neuron.h - Neural Network Definitions for LLM Translator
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

/** @file neuron.h
 *  @brief Neural network data structures and function declarations
 *
 *  This header defines the compact neural network structure used by the
 *  sigmoid neuron translator for GNU Hurd. The design follows Claude
 *  Delannoy's style with clear, educational, and maintainable code.
 */

#ifndef NEURON_H
#define NEURON_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <math.h>       /* For expf() */


/*****************************************************************************
 *                                                                           *
 *                         CONSTANT DEFINITIONS                             *
 *                                                                           *
 *  Neural network parameters and limits for memory-efficient implementation  *
 *                                                                           *
 *****************************************************************************/
/* --- Model file format --- */
/* Every .nn file starts with a magic number and a format version, so
 * network_load() can reject files it does not know how to read.
 *
 * Version 2 removed the unused spiking-model fields (threshold, leak
 * rate, refractory length) from NetworkTopology: the model is a pure
 * sigmoid feedforward pass and these parameters were never read by
 * network_forward().  Files written by version 1 are rejected. */
#define NET_FILE_MAGIC     0x4E455552u   /* 'N' 'E' 'U' 'R' */
#define NET_FILE_VERSION   2u
/* Version 4 (brain-inspired dynamics): adds the leaky hidden state[],
 * tau/dt time constants, the last-input timestamp, per-layer modulation
 * gains, the per-neuron energy budget, the rate output mode and the
 * recurrent weights.  Versions 2 and 3 remain loadable. */
#define NET_FILE_VERSION_BIO 4u
/* Version 3 (phase 4): sparse trillion-parameter models.  Layer sizes
 * become 32-bit and the weight matrix is stored as (index, value)
 * pairs, so a topology such as 1000000,1000000,1000 declares 10^12
 * logical weights while only the non-zero entries are materialized.
 * Version 2 files remain loadable; version 1 files are rejected. */
#define NET_FILE_VERSION_SPARSE 3u
/* Version 5 (phase C2): v4 payload + a fixed training-metadata trailer
 * (learning rate, epochs, final loss, timestamp).  The weight layout is
 * unchanged; v2/v3/v4 files remain loadable, v1 is rejected. */
#define NET_FILE_VERSION_TRAINED 5u
#define NET_TRAIN_MAGIC 0x35524E54u   /* 'T' 'R' 'N' '5' */
#define NET_TRAIN_VERSION 1u

/** Fixed-size trailer appended to a v5 file after the v4 extra block. */
typedef struct NetTrainTrailer {
    uint32_t magic;          /* NET_TRAIN_MAGIC */
    uint16_t version;        /* NET_TRAIN_VERSION */
    uint16_t reserved;
    double   learning_rate;
    uint64_t epochs;
    double   final_loss;
    int64_t  trained_at;     /* unix seconds */
    uint32_t reserved2[2];
} NetTrainTrailer;           /* 48 bytes */

/* --- Safe upper limits (protection against fuzzed/malicious files) ---
 * A model file is untrusted input: these ceilings bound how much memory
 * a single load is allowed to request, whatever the file claims. */
#define NET_MAX_TOTAL_NEURONS  (16u  * 1024u * 1024u)   /* 16M  */
#define NET_MAX_TOTAL_WEIGHTS  (256u * 1024u * 1024u)   /* 256M */
#define NET_MAX_TOTAL_BIASES   NET_MAX_TOTAL_NEURONS

/** Maximum number of layers in the neural network */
#define MAX_LAYERS 8

/** Maximum number of neurons per layer: layer_sizes[] is uint16_t,
 *  so 65535 is the hard storage ceiling (larger values must be
 *  refused with EINVAL, never silently wrapped).  Million-neuron
 *  systems are built as ensembles of instances (see orchestrator);
 *  the NET_MAX_TOTAL_* ceilings above still bound each network. */
#define MAX_NEURONS_PER_LAYER 65535u

/* Phase 4 (sparse models): 32-bit layer sizes and the logical ceiling.
 * 10^12 parameters (1000 milliards) fit in 64 bits; the materialized
 * weight count (nnz) stays bounded by NET_SPARSE_MAX_NNZ. */
#define MAX_NEURONS_PER_LAYER_WIDE 1000000u   /* 10^6 per layer */
#define NET_MAX_TOTAL_WEIGHTS_LOGICAL ((size_t)1 << 44)  /* 16 billions milliards */
#define NET_SPARSE_DEFAULT_NNZ (1u << 20)     /* 1M materialized weights */
#define NET_SPARSE_MAX_NNZ     (16u * 1024u * 1024u) /* 16M entries max */

/** SIMD alignment for memory allocation */
#define SIMD_ALIGNMENT 16

/** Initial neuron voltage (millivolts).
 * The voltages array is scratch state between passes; this constant
 * fills it at init and reset time.  It is NOT a spiking mechanism:
 * the model is a pure sigmoid feedforward pass (see network_forward
 * in src/neuron.c), so no threshold/leak/refractory parameters
 * exist. */
#define RESET_POTENTIAL (-80.0f)

/** Default network topology: input=10, hidden=20, output=5 */
#define DEFAULT_LAYER_SIZES {10, 20, 5}
#define DEFAULT_LAYER_COUNT 3

/* --- Brain-inspired dynamics (format v4, all optional at runtime) --- */
#define DEFAULT_TAU  20.0    /* membrane time constant, ms */
#define DEFAULT_DT   1.0     /* integration step, ms */
#define DEFAULT_F_MAX 100.0  /* rate mode: max firing frequency, Hz */


/*****************************************************************************
 *                                                                           *
 *                          DATA STRUCTURES                                 *
 *                                                                           *
 *  Memory layout: [voltages][weights][biases][input_buffer][output_buffer] *
 *                                                                           *
 *****************************************************************************/

/** Network topology configuration.
 * This structure is serialized as-is into .nn files (see
 * network_save/network_load), so its layout is part of the file
 * format: NET_FILE_VERSION is bumped whenever it changes. */
typedef struct NetworkTopology {
    uint8_t layer_count;            /**< Number of layers (2-8) */
    uint16_t layer_sizes[MAX_LAYERS]; /**< Neurons per layer */
    uint16_t input_size;             /**< Input layer size */
    uint16_t output_size;            /**< Output layer size */
    float reset_potential;          /**< Initial voltage of the scratch
                                         array (mV); see RESET_POTENTIAL */
    uint8_t padding[3];              /**< Keep the struct 4-byte aligned
                                         and the layout explicit */
} NetworkTopology;

/** One materialized non-zero weight of a sparse (v3) model: LOGICAL
 * index into the dense weight matrix, then the value. */
typedef struct SparseWeight {
    uint64_t index;                 /**< row-major index in [0, total_weights) */
    float    value;
} SparseWeight;

/** Topology as serialized in .nn v3 files: 32-bit layer sizes. */
typedef struct NetworkTopologyV3 {
    uint8_t  layer_count;
    uint8_t  padding[3];
    uint32_t layer_sizes[MAX_LAYERS];
    uint32_t input_size;
    uint32_t output_size;
    float    reset_potential;
    uint8_t  reserved[4];
} NetworkTopologyV3;

/** Compact neural network with contiguous memory allocation */
typedef struct CompactNeuralNetwork {
    NetworkTopology topology;       /**< Network architecture */
    size_t total_neurons;           /**< Total neurons across all layers */
    size_t total_weights;           /**< Total weights */
    size_t total_biases;            /**< Total biases */
    size_t layer_offsets[MAX_LAYERS]; /**< Starting index of each layer */
    size_t weight_offsets[MAX_LAYERS - 1]; /**< Weight matrix offsets */
    size_t bias_offsets[MAX_LAYERS]; /**< Bias vector offsets */
    
    /* Contiguous memory block pointers */
    float *voltages;                 /**< Neuron membrane potentials */
    float *weights;                 /**< Synaptic weights */
    float *biases;                  /**< Neuron biases */
    float *input_buffer;            /**< Input data buffer */
    float *output_buffer;           /**< Output data buffer */
    
    void *memory_block;             /**< Single allocated memory block */
    size_t memory_block_size;        /**< Total memory allocated */
    
    /* Runtime state */
    bool initialized;               /**< Network initialization flag */
    bool needs_reset;               /**< Reset required flag */
    size_t forward_pass_count;      /**< Number of forward passes */
    size_t neuron_activations;       /**< Total neuron activations */

    /* Phase 4: sparse trillion-parameter models (.nn v3).  When SPARSE
     * is set, wide_sizes[] holds the true 32-bit layer sizes and the
     * weight matrix is logical: only sparse_weights[0..nnz) exist. */
    bool sparse;                    /**< Sparse (v3) model flag */
    uint32_t wide_sizes[MAX_LAYERS];/**< Layer sizes when sparse */
    size_t nnz;                     /**< Materialized non-zero weights */
    SparseWeight *sparse_weights;   /**< nnz entries, sorted by index */

    /* Brain-inspired dynamics (format v4).  All default to the plain
     * feedforward behavior until the matching command enables them. */
    float *state;                   /**< Leaky hidden state, one per neuron */
    float *prev_state;              /**< Previous-step state (recurrence delay) */
    double tau;                     /**< Membrane time constant (ms) */
    double dt;                      /**< Integration step (ms) */
    int64_t last_input_sec;         /**< Timestamp of the last input */
    int64_t last_input_nsec;
    float modulation[MAX_LAYERS];   /**< Per-layer gain (neuromodulation) */
    double energy_budget;           /**< Energy budget per neuron (0=off) */
    float *energy;                  /**< Remaining energy per neuron */
    bool rate_mode;                 /**< Output = firing rate instead of prob */
    double f_max;                   /**< Max firing rate (Hz) in rate mode */
    /* Recurrent (top-down) connections: rec from layer REC_DST to
     * layer REC_SRC, applied to the previous step's state, one-step
     * delayed so a single sweep stays computable. */
    int rec_src;                    /**< Source layer index, -1 = none */
    int rec_dst;                    /**< Destination layer index */
    size_t total_rec_weights;       /**< rec layer size products */
    float *rec_weights;             /**< Dense recurrent weights */

    /* Phase C2 (format v5): training metadata, set by `traininfo` or
     * read from a v5 trailer; saved back only when has_train_info. */
    bool     has_train_info;
    double   train_lr;
    uint64_t train_epochs;
    double   train_loss;
    int64_t  train_at;
    /* Sharding (phase E3): active compute range [slice_first, slice_last]
     * (1-based layer indices).  0 means "unset" = the full range
     * 1..layer_count-1.  With a slice active, the input width is the size
     * of layer slice_first-1 and the output is layer slice_last, so one
     * model can be chained across several /llm nodes. */
    uint8_t slice_first;            /**< First computed layer, 0 = 1 */
    uint8_t slice_last;             /**< Last computed layer, 0 = last */
} CompactNeuralNetwork;

/* Layer-size / input / output accessors that work for both dense (v2)
 * and sparse (v3) networks. */
static inline uint32_t net_layer_size(const CompactNeuralNetwork *net,
                                      uint8_t i)
{
    return net->sparse ? net->wide_sizes[i] : net->topology.layer_sizes[i];
}
static inline uint32_t net_input_size(const CompactNeuralNetwork *net)
{
    return net->sparse ? net->wide_sizes[0] : net->topology.input_size;
}
static inline uint32_t net_output_size(const CompactNeuralNetwork *net)
{
    return net->sparse ? net->wide_sizes[net->topology.layer_count - 1]
                       : net->topology.output_size;
}

/* Sharding (phase E3): active compute range and its I/O widths. */
static inline uint8_t net_slice_first(const CompactNeuralNetwork *net)
{
    return net->slice_first ? net->slice_first : 1;
}
static inline uint8_t net_slice_last(const CompactNeuralNetwork *net)
{
    return net->slice_last ? net->slice_last
                           : (uint8_t)(net->topology.layer_count - 1);
}
static inline uint32_t net_slice_in_size(const CompactNeuralNetwork *net)
{
    return net_layer_size(net, (uint8_t)(net_slice_first(net) - 1));
}
static inline uint32_t net_slice_out_size(const CompactNeuralNetwork *net)
{
    return net_layer_size(net, net_slice_last(net));
}

/* Widest layer of the network (works for dense and sparse models). */
static inline uint32_t net_max_layer_size(const CompactNeuralNetwork *net)
{
    uint32_t m = net_layer_size(net, 0);
    for (uint8_t i = 1; i < net->topology.layer_count; i++) {
        uint32_t s = net_layer_size(net, i);
        if (s > m)
            m = s;
    }
    return m;
}

/* Allocated capacity, in floats, of the I/O buffers inside the arena.
 * Both buffers are sized to the widest layer, so the output of ANY valid
 * `slice A:B` fits.  The `slice` command still validates the requested
 * range against these capacities before activating it. */
static inline uint32_t net_input_capacity(const CompactNeuralNetwork *net)
{
    return net_max_layer_size(net);
}
static inline uint32_t net_output_capacity(const CompactNeuralNetwork *net)
{
    return net_max_layer_size(net);
}


/*****************************************************************************
 *                                                                           *
 *                      FUNCTION DECLARATIONS                              *
 *                                                                           *
 *****************************************************************************/

/**
 * @brief Initialize the neural network with specified topology
 * Zero-initialize the object before first use. Reinitialization is
 * transactional: failures preserve the previous network.
 * 
 * @param net         Pointer to network structure
 * @param layer_count Number of layers (2-8)
 * @param layer_sizes Array of neuron counts per layer
 * @return            0 on success, -1 on error (errno set)
 */
int network_init(CompactNeuralNetwork *net,
                uint8_t layer_count,
                const uint16_t *layer_sizes);

/**
 * @brief Initialize a SPARSE network with 32-bit layer sizes (phase 4).
 * The logical weight count may reach 10^12 and beyond; only NNZ
 * non-zero weights are materialized (deterministic pseudo-random
 * indices and values, sorted by index).  Dense-only state (voltages,
 * biases, buffers) is still allocated contiguously.
 * @param net         Pointer to network structure
 * @param layer_count Number of layers (2-8)
 * @param layer_sizes Array of neuron counts per layer (uint32, may
 *                    exceed MAX_NEURONS_PER_LAYER up to
 *                    MAX_NEURONS_PER_LAYER_WIDE)
 * @param nnz         Number of non-zero weights to materialize
 *                    (0 selects NET_SPARSE_DEFAULT_NNZ)
 * @return            0 on success, -1 on error (errno set)
 */
int network_init_sparse(CompactNeuralNetwork *net,
                        uint8_t layer_count,
                        const uint32_t *layer_sizes,
                        size_t nnz);

/**
 * @brief Parse a topology string into 32-bit layer sizes (phase 4).
 * Accepts values up to MAX_NEURONS_PER_LAYER_WIDE, unlike
 * parse_config_string which is bounded to MAX_NEURONS_PER_LAYER.
 * @return Number of layers parsed, or -1 on error
 */
int parse_config_string_wide(const char *config_str,
                             uint32_t *layer_sizes,
                             int max_layers);

/**
 * @brief Free all network resources
 * 
 * @param net Pointer to network structure
 */
void network_free(CompactNeuralNetwork *net);

/**
 * @brief Reset network state (voltages to reset potential)
 * 
 * @param net Pointer to network structure
 */
void network_reset(CompactNeuralNetwork *net);

/**
 * @brief Perform forward pass through the network
 * 
 * @param net Pointer to initialized network
 */
void network_forward(CompactNeuralNetwork *net);

/**
 * @brief Sigmoid activation function (inline for performance)
 * 
 * @param x Input value
 * @return   sigmoid(x) = 1 / (1 + exp(-x))
 */
static inline float sigmoidf(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/**
 * @brief Parse configuration string (e.g., "10,20,5") into layer sizes
 * 
 * @param config_str Configuration string
 * @param layer_sizes Output array for layer sizes
 * @param max_layers  Maximum number of layers to parse
 * @return            Number of layers parsed, or -1 on error
 */
int parse_config_string(const char *config_str,
                       uint16_t *layer_sizes,
                       int max_layers);

/**
 * @brief Parse input string and run forward pass
 * 
 * @param net       Pointer to network
 * @param input_str Comma/space-separated input values
 * @return          true if input was valid and forward pass executed
 */
bool parse_input_string(CompactNeuralNetwork *net,
                       const char *input_str);

/**
 * @brief Save network state to file
 * 
 * @param net      Pointer to network
 * @param filename Path to save file
 * @return          true on success, false on failure
 */
bool network_save(const CompactNeuralNetwork *net,
                 const char *filename);

/**
 * @brief Load network state from file
 * 
 * @param net      Pointer to network
 * @param filename Path to load file
 * @return          true on success, false on failure
 */
bool network_load(CompactNeuralNetwork *net,
                 const char *filename);


#endif /* NEURON_H */
