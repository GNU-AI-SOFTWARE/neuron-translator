/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * ---------------------------------------------------------------------
 *  DEVELOPER NOTE (Delannoy style)
 * ---------------------------------------------------------------------
 *  Role of this file: the translator's text protocol.  Each
 *  line written to /llm<N> is ONE command (never a NUL, never
 *  multiple lines): topology, input, slice, tau, mod, energy,
 *  mode, llm ..., etc.  network_command() splits, validates, executes.
 *
 *  Major point of attention (phase E3, sharding): the
 *  `slice A:B` command must be validated with the REQUESTED values (A and B),
 *  not with the current state — the net_slice_* accessors read
 *  the old state.  We therefore check that layer(A-1) and layer(B) fit
 *  in the allocated buffers (largest layer, see neuron.h).
 *
 *  The recurrent weight allocation (`rec A:B`) is capped at
 *  NET_MAX_TOTAL_WEIGHTS : an unbounded layer[dst]*layer[src] product
 *  could once wrap on 32-bit size_t (heap overflow).
 * ---------------------------------------------------------------------
 */
#include "commands.h"
#include "llm-cmd.h"
#include "analyze.h"
#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

/* libports can run trivfs callbacks for concurrent client requests on
 * several threads: serialize the whole command path — the sigmoid
 * network state AND the llm statics (g_llm/g_last/g_hidden) are
 * process-global and were corrupted under concurrent load on the Hurd
 * VM. */
static pthread_mutex_t cmd_lock = PTHREAD_MUTEX_INITIALIZER;

int network_command(CompactNeuralNetwork *net, const char *data, size_t length)
{
    if (!net || !data) return EINVAL;
    if (!length) return 0;
    if (length > NETWORK_COMMAND_MAX) return EMSGSIZE;
    if (memchr(data, '\0', length)) return EINVAL;
    char *command = malloc(length + 1);
    if (!command) return ENOMEM;
    pthread_mutex_lock(&cmd_lock);
    memcpy(command, data, length);
    command[length] = '\0';
    char *tail = command;
    for (char *scan = command; *scan; scan++)
        if (!isspace((unsigned char)*scan)) tail = scan + 1;
    *tail = '\0';
    char *p = command;
    while (*p == ' ' || *p == '\t') p++;
    int error = EINVAL;
    if (!*p || strchr(p, '\n') || strchr(p, '\r')) goto done;


    /* Generative LLM commands are routed to the llm core; they are
     * orthogonal to the sigmoid network commands below. */
    if (!strncmp(p, "gen ", 4) || !strncmp(p, "genx ", 5)
        || !strncmp(p, "bpe ", 4) || !strncmp(p, "train ", 6)
        || !strncmp(p, "llm ", 4)) {
        char *note = NULL;
        size_t note_len = 0;
        error = llm_node_command(p, &note, &note_len);
        free(note);
        goto done;
    }

    /* analyze <text>: semantic analysis of the prompt (error signature,
     * intent, language, score_boost) served in the status — used
     * to rank answers better than a generic answer. */
    if (!strncmp(p, "analyze ", 8)) {
        struct neuron_analysis a;
        if (neuron_analyze(p + 8, &a) != 0) {
            error = EINVAL;
            goto done;
        }
        char js[512];
        if (neuron_analysis_json(&a, js, sizeof js) == 0) {
            error = EMSGSIZE;
            goto done;
        }
        analyze_set_last(js);
        error = 0;
        goto done;
    }

    if (!strcmp(p, "reset")) {
        if (!net->initialized) goto done;
        network_reset(net);
        error = 0;
        goto done;
    }
    /* Explicit verbs disambiguate integer inputs from layer sizes. The
     * legacy numeric form keeps its historical topology-first meaning. */
    char *argument = p;
    while (*argument && !isspace((unsigned char)*argument)) argument++;
    if (*argument) {
        char saved = *argument;
        *argument++ = '\0';
        while (isspace((unsigned char)*argument)) argument++;
        if (!strcmp(p, "save") || !strcmp(p, "load")) {
            errno = 0;
            bool ok = *argument && (!strcmp(p, "save")
                ? network_save(net, argument) : network_load(net, argument));
            error = ok ? 0 : (errno ? errno : EINVAL);
            goto done;
        }
        if (!strcmp(p, "input")) {
            error = parse_input_string(net, argument) ? 0 : EINVAL;
            goto done;
        }
        /* Brain-inspired dynamics (format v4). */
        if (!strcmp(p, "tau")) {
            double v = strtod(argument, NULL);
            if (!net->initialized || !(v > 0.0) || v > 1e9) {
                error = EINVAL;
                goto done;
            }
            net->tau = v;
            error = 0;
            goto done;
        }
        if (!strcmp(p, "dt")) {
            double v = strtod(argument, NULL);
            if (!net->initialized || !(v > 0.0) || v > 1e9) {
                error = EINVAL;
                goto done;
            }
            net->dt = v;
            error = 0;
            goto done;
        }
        if (!strcmp(p, "mod")) {
            /* mod 1.0,1.2,0.8 — one gain per layer */
            if (!net->initialized) { error = EINVAL; goto done; }
            int i = 0;
            char *q = argument;
            while (*q && i < MAX_LAYERS) {
                while (*q == ' ' || *q == ',') q++;
                if (!*q) break;
                char *end;
                double v = strtod(q, &end);
                if (end == q || !(v >= 0.0) || v > 100.0) {
                    error = EINVAL;
                    goto done;
                }
                net->modulation[i++] = (float)v;
                q = end;
            }
            if (i == 0) { error = EINVAL; goto done; }
            for (; i < MAX_LAYERS; i++)
                net->modulation[i] = net->modulation[i - 1];
            error = 0;
            goto done;
        }
        if (!strcmp(p, "energy")) {
            double v = strtod(argument, NULL);
            if (!net->initialized || v < 0.0 || v > 1e12) {
                error = EINVAL;
                goto done;
            }
            net->energy_budget = v;
            if (net->energy)
                for (size_t i = 0; i < net->total_neurons; i++)
                    net->energy[i] = (float)v;
            error = 0;
            goto done;
        }
        /* Phase C2 (format v5): training metadata, saved as the v5
         * trailer: traininfo <lr> <epochs> <loss> */
        if (!strcmp(p, "traininfo")) {
            char *q = argument;
            char *end;
            double lr = strtod(q, &end);
            if (end == q || !net->initialized || !(lr >= 0.0) || lr > 1e6) {
                error = EINVAL;
                goto done;
            }
            q = end;
            while (*q == ' ') q++;
            long long epochs = strtoll(q, &end, 10);
            if (end == q || epochs < 0 || epochs > 1000000000LL) {
                error = EINVAL;
                goto done;
            }
            q = end;
            while (*q == ' ') q++;
            double loss = strtod(q, &end);
            if (end == q || !(loss >= 0.0) || loss > 1e12) {
                error = EINVAL;
                goto done;
            }
            net->has_train_info = true;
            net->train_lr = lr;
            net->train_epochs = (uint64_t)epochs;
            net->train_loss = loss;
            net->train_at = (int64_t)time(NULL);
            error = 0;
            goto done;
        }
        if (!strcmp(p, "mode")) {
            if (!net->initialized) { error = EINVAL; goto done; }
            if (!strcmp(argument, "rate")) net->rate_mode = true;
            else if (!strcmp(argument, "prob")) net->rate_mode = false;
            else { error = EINVAL; goto done; }
            error = 0;
            goto done;
        }
        if (!strcmp(p, "fmax")) {
            double v = strtod(argument, NULL);
            if (!net->initialized || !(v > 0.0) || v > 1e9) {
                error = EINVAL;
                goto done;
            }
            net->f_max = v;
            error = 0;
            goto done;
        }
        if (!strcmp(p, "slice")) {
            /* Phase E3 (sharding): restrict the forward pass to the
             * layer range A:B.  "slice full" (or "slice 0") restores the
             * full range.  Input width becomes layer A-1's size, output
             * becomes layer B's size — this is how one model is chained
             * across several /llm nodes. */
            if (!net->initialized) { error = EINVAL; goto done; }
            if (!strcmp(argument, "full") || !strcmp(argument, "0")) {
                net->slice_first = 0;
                net->slice_last = 0;
                error = 0;
                goto done;
            }
            char *colon = strchr(argument, ':');
            if (!colon) { error = EINVAL; goto done; }
            *colon = '\0';
            char *end;
            long a = strtol(argument, &end, 10);
            if (end == argument || *end) { error = EINVAL; goto done; }
            long b = strtol(colon + 1, &end, 10);
            if (end == colon + 1 || *end) { error = EINVAL; goto done; }
            int lc = net->topology.layer_count;
            if (a < 1 || b < a || b > lc - 1) { error = EINVAL; goto done; }
            /* Validate the PROSPECTIVE range A:B against the actually
             * allocated I/O buffers (checked before slice_first/last are
             * updated, since the accessors read the old range): a slice
             * wider than its buffer would overflow the arena in
             * network_forward(). */
            if (net_layer_size(net, (uint8_t)(a - 1)) > net_input_capacity(net)
                || net_layer_size(net, (uint8_t)b) > net_output_capacity(net)) {
                error = EINVAL; goto done;
            }
            net->slice_first = (uint8_t)a;
            net->slice_last = (uint8_t)b;
            error = 0;
            goto done;
        }
        if (!strcmp(p, "topology") || !strcmp(p, "topology-sparse")) {
            /* Phase 4: 32-bit layer sizes.  "topology" auto-selects the
             * sparse (v3) initializer when a layer exceeds the dense
             * 16-bit ceiling or the dense weight cap; "topology-sparse"
             * forces it and accepts an optional nnz budget. */
            bool force_sparse = !strcmp(p, "topology-sparse");
            uint32_t layers[MAX_LAYERS];
            size_t nnz = 0;
            char *nnz_arg = NULL;
            if (force_sparse) {
                char *sp = strchr(argument, ' ');
                if (sp) {
                    *sp = '\0';
                    nnz_arg = sp + 1;
                    while (*nnz_arg == ' ' || *nnz_arg == '\t') nnz_arg++;
                    if (*nnz_arg)
                        nnz = (size_t)strtoull(nnz_arg, NULL, 10);
                }
            }
            /* "rec A:B" suffix is not part of the layer list */
            char *rec = strstr(argument, " rec ");
            if (rec != NULL)
                *rec = '\0';
            int count = parse_config_string_wide(argument, layers, MAX_LAYERS);
            if (count > 0) {
                uint64_t total_w = 0;
                for (int i = 1; i < count; i++)
                    total_w += (uint64_t)layers[i] * layers[i - 1];
                bool big = force_sparse;
                for (int i = 0; i < count && !big; i++)
                    if (layers[i] > MAX_NEURONS_PER_LAYER)
                        big = true;
                if (!big && total_w > NET_MAX_TOTAL_WEIGHTS)
                    big = true;
                if (big)
                    error = network_init_sparse(net, (uint8_t)count, layers,
                                                nnz) == 0 ? 0 : errno;
                else {
                    uint16_t dense[MAX_LAYERS];
                    for (int i = 0; i < count; i++)
                        dense[i] = (uint16_t)layers[i];
                    error = network_init(net, (uint8_t)count, dense) == 0
                        ? 0 : errno;
                }
                /* "rec A:B" — top-down recurrence from the layer of size A
                 * to the layer of size B, one step delayed. */
                if (error == 0 && rec != NULL) {
                    {
                        long sa, sb;
                        if (sscanf(rec + 5, "%ld:%ld", &sa, &sb) == 2) {
                            int src = -1, dst = -1;
                            for (int i = 0; i < count; i++) {
                                if (src < 0 && (long)layers[i] == sa)
                                    src = i;
                                if (dst < 0 && (long)layers[i] == sb)
                                    dst = i;
                            }
                            int target = dst == 0 ? 1 : dst;
                            if (src > 0 && dst >= 0 && dst < src
                                && target < count) {
                                size_t rw = (size_t)layers[target]
                                          * (size_t)layers[src];
                                if (rw > NET_MAX_TOTAL_WEIGHTS
                                    || rw > SIZE_MAX / sizeof(float)) {
                                    error = EFBIG;   /* cap the allocation */
                                } else {
                                free(net->rec_weights);
                                net->rec_weights = malloc(rw * sizeof(float));
                                if (net->rec_weights) {
                                    net->rec_src = src;
                                    net->rec_dst = target;
                                    net->total_rec_weights = rw;
                                    for (size_t k = 0; k < rw; k++) {
                                        uint32_t seed =
                                            (uint32_t)k * 2654435761U;
                                        float r =
                                            (float)(seed & 0x007FFFFF)
                                            / (float)0x007FFFFF;
                                        net->rec_weights[k] =
                                            r * 0.2f - 0.1f;
                                    }
                                } else {
                                    error = ENOMEM;
                                }
                                }
                            } else {
                                error = EINVAL;   /* bad rec layers */
                            }
                        } else {
                            error = EINVAL;
                        }
                    }
                }
            }
            goto done;
        }
        /* Restore the original string for the legacy parser. */
        char *end = p + strlen(p);
        *end = saved;
    }
    uint16_t layers[MAX_LAYERS];
    int count = parse_config_string(p, layers, MAX_LAYERS);
    if (count > 0)
        error = network_init(net, (uint8_t)count, layers) == 0 ? 0 : errno;
    else
        error = parse_input_string(net, p) ? 0 : EINVAL;
done:
    pthread_mutex_unlock(&cmd_lock);
    free(command);
    return error;
}

static int append(char *text, size_t capacity, size_t *length,
                  const char *format, ...)
{
    va_list args;
    va_start(args, format);
    int count = vsnprintf(text + *length, capacity - *length, format, args);
    va_end(args);
    if (count < 0 || (size_t)count >= capacity - *length) return EOVERFLOW;
    *length += (size_t)count;
    return 0;
}

int network_status(const CompactNeuralNetwork *net, char **text, size_t *length)
{
    if (!net || !net->initialized || !text || !length) return EINVAL;
    /* The write path (network_command, e.g. "load") frees/reallocates
     * net->output_buffer and the other fields read below while holding
     * cmd_lock; take it here too so a concurrent read cannot race a
     * load (heap-use-after-free). */
    pthread_mutex_lock(&cmd_lock);
    size_t capacity = 2048 + (size_t)net_output_size(net) * 80;
    char *buffer = malloc(capacity);
    if (!buffer) return ENOMEM;
    size_t used = 0;
    int error;
#define ADD(...) do { error = append(buffer, capacity, &used, __VA_ARGS__); \
                     if (error) goto fail; } while (0)
    ADD("LLM Sigmoid Neuron Translator - GNU Hurd\n"
        "===========================================\n\nNetwork: %u layers",
        (unsigned)net->topology.layer_count);
    for (unsigned i = 0; i < net->topology.layer_count; i++)
        ADD(", %u", (unsigned)net_layer_size(net, (uint8_t)i));
    if (net->sparse)
        ADD(" (sparse v3, nnz=%zu)", net->nnz);
    ADD("\nSlice: %u:%u (input %u, output %u)\n",
        (unsigned)net_slice_first(net), (unsigned)net_slice_last(net),
        (unsigned)net_slice_in_size(net), (unsigned)net_slice_out_size(net));
    ADD("\n\nMemory: %.2f KB, Neurons: %zu, Weights: %zu\n\n"
        "Parameters: %zu logical%s\n  Reset Potential: %.2f mV\n\nOutput:\n",
        (double)net->memory_block_size / 1024, net->total_neurons,
        net->total_weights,
        net->total_weights + net->total_biases,
        net->sparse ? " (sparse)" : "",
        (double)net->topology.reset_potential);
    for (size_t i = 0; i < net_slice_out_size(net); i++)
        ADD("  [%zu]: %.6f\n", i, (double)net->output_buffer[i]);
    if (net->has_train_info)
        ADD("\nTrained (v5): lr=%.6g, epochs=%llu, final loss=%.6g, "
            "at=%lld\n",
            net->train_lr, (unsigned long long)net->train_epochs,
            net->train_loss, (long long)net->train_at);
    ADD("\nDynamics (v4): tau=%.1f ms, dt=%.1f ms, mode=%s%s, "
        "last input=%lld.%09lld, energy=%.0f%s\n",
        net->tau, net->dt, net->rate_mode ? "rate" : "prob",
        net->rec_src >= 0 ? ", rec top-down" : "",
        (long long)net->last_input_sec, (long long)net->last_input_nsec,
        net->energy_budget,
        net->rec_src >= 0 ? "" : "");
    ADD("\nStatistics:\n  Forward Passes: %zu\n  Neuron Activations: %zu\n",
        net->forward_pass_count, net->neuron_activations);
    const char *gen = llm_last_output();
    if (gen && *gen)
        ADD("\nLLM generation (last):\n  %s\n", gen);
    const char *ana = analyze_last_output();
    if (ana && *ana)
        ADD("\nAnalysis (last):\n  %s\n", ana);
    /* phase 1.5: pipeline shard outputs, machine-readable for the
     * orchestrator (%.9g round-trips float32 exactly) */
    {
        float h[LLM_CMD_HIDDEN_MAX];
        size_t hn = llm_last_hidden(h, LLM_CMD_HIDDEN_MAX);
        if (hn) {
            ADD("LLM hidden (last):");
            for (size_t i = 0; i < hn; i++)
                ADD(" %.9g", (double)h[i]);
            ADD("\n");
        }
        if (llm_has_next())
            ADD("LLM next: %u\n", (unsigned)llm_last_next());
    }
    ADD("\nCommands (one complete command per write):\n"
        "  topology 10,20,5 [rec 20:10]\n"
        "  topology-sparse 1000000,1000000,1000 [nnz]\n"
        "  input v1,...,v%u\n"
        "  tau 20.0 | dt 1.0 | mod 1.0,1.2,0.8 | energy 100\n"
        "  mode rate|prob | fmax 100\n"
        "  slice A:B | slice full  (shard the forward pass, phase E3)\n"
        "  reset\n  save /path/model.nn\n  load /path/model.nn\n"
        "  gen <prompt>\n  llm slice A:B | llm kvreset | llm step <pos> token <id> | llm step <pos> vec ... | llm sample <t> <k> <p> <seed> | llm tok2text i,...\n  genx <temp> <topk> <topp> <max> <seed> <prompt...>\n  bpe <corpus> <n_merges>\n  train /path/corpus.txt\n"
        "  llm save /path/model.llm\n  llm load /path/model.llm\n"
        "  analyze <texte>   (analyse sémantique : intention, erreur, score)\n",
        (unsigned)net_input_size(net));
#undef ADD
    *text = buffer;
    *length = used;
    pthread_mutex_unlock(&cmd_lock);
    return 0;
fail:
    free(buffer);
    pthread_mutex_unlock(&cmd_lock);
    return error;
}
