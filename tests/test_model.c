/* SPDX-License-Identifier: GPL-3.0-or-later
 * SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */

/*
 * test_model.c — conformance tests of the compute core (neuron.c).
 *
 * The .nn format is the contract between this translator and the
 * external trainer (see README, "The .nn Model Format"): these tests
 * pin down the promises the rest of the stack relies on:
 *
 *   - the pseudo-random initialization is deterministic and bounded,
 *     exactly as documented (a wiring placeholder, not a trainer);
 *   - save / load round-trips weights, biases and outputs untouched;
 *   - the file really carries the magic and the format version, and
 *     a file of another version is rejected, leaving errno EINVAL.
 *
 * Pure C23/POSIX: no Hurd, no trivfs, no network — the suite runs
 * on any system, like the parser tests of httpfs-translator.
 */

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "neuron.h"
#include "commands.h"

static int failures = 0;

/* check — report one named assertion; the harness stays quiet about
 * what passes and names what does not. */
static void check (const char *name, int ok)
{
    printf ("%s: %s\n", name, ok ? "OK" : "FAIL");
    if (!ok)
        failures++;
}

int main (void)
{
    /* --- v5: training metadata round-trip (phase C2) ----------- */
    {
        uint16_t layers[MAX_LAYERS] = {4, 6, 3};
        CompactNeuralNetwork t = {0}, u = {0};

        if (network_init (&t, 3, layers) != 0)
            {
                perror ("network_init v5");
                return 2;
            }
        check ("v5: no train info by default", !t.has_train_info);
        t.has_train_info = true;
        t.train_lr = 0.05;
        t.train_epochs = 200;
        t.train_loss = 0.001234;
        t.train_at = 1767225600;
        check ("save v5", network_save (&t, "test-model-v5.nn"));
        /* the file header must say version 5 */
        {
            FILE *f = fopen ("test-model-v5.nn", "rb");
            unsigned char hdr[6] = {0};

            if (f != NULL)
                {
                    if (fread (hdr, 1, 6, f) == 6)
                        check ("v5: header version is 5",
                               hdr[4] == 5 && hdr[5] == 0);
                    else
                        check ("v5: header version is 5", 0);
                    fclose (f);
                }
            else
                check ("v5: header version is 5", 0);
        }
        if (network_init (&u, 3, layers) != 0)
            {
                perror ("network_init v5 load");
                return 2;
            }
        check ("load v5", network_load (&u, "test-model-v5.nn"));
        check ("v5: train info survives the round-trip",
               u.has_train_info && u.train_lr == 0.05
               && u.train_epochs == 200
               && fabs (u.train_loss - 0.001234) < 1e-12
               && u.train_at == 1767225600);
        /* v4 files (no trailer) still load and carry no train info */
        check ("save v4 (no traininfo)", (t.has_train_info = false,
                                          network_save (&t, "test-model-v4.nn")));
        {
            CompactNeuralNetwork v = {0};

            network_init (&v, 3, layers);
            check ("load v4", network_load (&v, "test-model-v4.nn"));
            check ("v4: no train info", !v.has_train_info);
        }
        /* a v5 trailer with a bad magic must be rejected */
        {
            FILE *f = fopen ("test-model-v5.nn", "r+b");

            if (f != NULL)
                {
                    fseek (f, -48, SEEK_END);
                    fputc ('X', f);
                    fclose (f);
                    CompactNeuralNetwork w = {0};

                    network_init (&w, 3, layers);
                    errno = 0;
                    check ("v5: bad trailer magic rejected",
                           !network_load (&w, "test-model-v5.nn")
                           && errno == EINVAL);
                }
        }
        unlink ("test-model-v5.nn");
        unlink ("test-model-v4.nn");
    }

    /* --- Two fresh networks must be seeded identically -------- */
    uint16_t layers[MAX_LAYERS] = DEFAULT_LAYER_SIZES;
    CompactNeuralNetwork a = {0}, b = {0};

    if (network_init (&a, DEFAULT_LAYER_COUNT, layers) != 0)
        {
            perror ("network_init");
            return 2;
        }
    if (network_init (&b, DEFAULT_LAYER_COUNT, layers) != 0)
        {
            perror ("network_init");
            return 2;
        }
    check ("deterministic init",
           memcmp (a.weights, b.weights,
                   a.total_weights * sizeof (float)) == 0);

    /* --- The documented seed range is [-0.2, 0.2] -------------- */
    int in_range = 1;
    for (size_t i = 0; i < a.total_weights; i++)
        if (a.weights[i] < -0.2f - 1e-6f || a.weights[i] > 0.2f + 1e-6f)
            in_range = 0;
    check ("weight range [-0.2, 0.2]", in_range);

    /* --- Forward pass, then save / load round-trip ------------ */
    for (uint16_t i = 0; i < a.topology.input_size; i++)
        a.input_buffer[i] =
            (float) (i + 1) / (float) (a.topology.input_size + 1);
    network_forward (&a);

    float out1[64];
    memcpy (out1, a.output_buffer,
            a.topology.output_size * sizeof (float));

    const char *path = "test-model.nn";
    check ("save v2", network_save (&a, path));

    network_free (&b);
    check ("load v2", network_load (&b, path));
    check ("same topology after load",
           b.topology.layer_count == a.topology.layer_count
               && b.topology.output_size == a.topology.output_size);
    check ("same weights after load",
           memcmp (a.weights, b.weights,
                   a.total_weights * sizeof (float)) == 0);
    check ("same biases after load",
           memcmp (a.biases, b.biases,
                   a.total_biases * sizeof (float)) == 0);

    /* load restores the output buffer from the saved voltages: no
     * extra forward needed (the leaky state is restored too). */
    check ("same outputs after round-trip",
           memcmp (out1, b.output_buffer,
                   a.topology.output_size * sizeof (float)) == 0);

    /* --- The header really is magic + version ----------------- */
    FILE *fp = fopen (path, "rb");
    unsigned char hdr[8] = { 0 };
    if (fp == nullptr || fread (hdr, 1, sizeof (hdr), fp) != sizeof (hdr))
        {
            perror ("read header");
            return 2;
        }
    fclose (fp);

    unsigned magic = (unsigned) hdr[0] | ((unsigned) hdr[1] << 8)
                   | ((unsigned) hdr[2] << 16) | ((unsigned) hdr[3] << 24);
    unsigned version = (unsigned) hdr[4] | ((unsigned) hdr[5] << 8);
    check ("magic NEUR", magic == NET_FILE_MAGIC);
    check ("format version 4 (v2 payload + dynamics block)",
           version == NET_FILE_VERSION_BIO);

    /* --- A version-1 file must be rejected -------------------- */
    fp = fopen (path, "r+b");
    if (fp == nullptr)
        {
            perror ("reopen");
            return 2;
        }
    unsigned forged = 1;
    fseek (fp, 4, SEEK_SET);
    fwrite (&forged, sizeof (uint16_t), 1, fp);
    fclose (fp);

    CompactNeuralNetwork c = {0};
    errno = 0;
    int rejected = !network_load (&c, path) && errno == EINVAL;
    check ("version 1 rejected", rejected);

    network_free (&a);
    network_free (&b);
    remove (path);

    /* --- Phase 4: sparse trillion-parameter model (.nn v3) ----- */
    /* 1000000,1000000,1000 declares exactly 10^12 logical weights
     * (1000 milliards de paramètres) with only nnz materialized. */
    {
        uint32_t big[MAX_LAYERS] = { 1000000u, 1000000u, 1000u };
        CompactNeuralNetwork s = {0};
        int rc = network_init_sparse (&s, 3, big, 4096);
        check ("sparse init 1000000,1000000,1000", rc == 0);
        if (rc == 0)
            {
                check ("10^12 logical weights",
                       s.total_weights ==
                       (size_t)1000000u * 1000000u + 1000u * 1000000u);
                check ("sparse flag set", s.sparse);
                check ("nnz materialized", s.nnz == 4096);
                check ("dense weights not allocated", s.weights == NULL);

                /* Forward pass with a small input vector: the input
                 * layer is 10^6 wide, so pad with zeros. */
                float *in = calloc (1000000u, sizeof (float));
                if (in != NULL)
                    {
                        in[0] = 0.5f;
                        in[1] = -0.25f;
                        memcpy (s.input_buffer, in, 1000000u * sizeof (float));
                        free (in);
                        network_forward (&s);
                        int finite = 1;
                        for (size_t i = 0; i < net_output_size (&s); i++)
                            if (!isfinite (s.output_buffer[i]))
                                finite = 0;
                        check ("sparse forward output finite", finite);
                        check ("sparse forward ran",
                               s.forward_pass_count == 1);
                    }

                /* save / load round-trip of the v3 format */
                char spath[] = "/tmp/neuron-sparse-test-XXXXXX";
                int sfd = mkstemp (spath);
                if (sfd >= 0)
                    {
                        close (sfd);
                        remove (spath);
                        check ("save v3 sparse", network_save (&s, spath));
                        CompactNeuralNetwork t = {0};
                        check ("load v3 sparse", network_load (&t, spath));
                        check ("v3 logical weights preserved",
                               t.total_weights == s.total_weights);
                        check ("v3 nnz preserved", t.nnz == s.nnz);
                        check ("v3 sparse entries preserved",
                               t.nnz == 0 ||
                               memcmp (t.sparse_weights, s.sparse_weights,
                                       t.nnz * sizeof (SparseWeight)) == 0);
                        network_free (&t);
                        remove (spath);
                    }
                network_free (&s);
            }

        /* A layer beyond the 32-bit ceiling (10^6) must be refused. */
        uint32_t huge[MAX_LAYERS] = { 1000001u, 1000u, 10u };
        CompactNeuralNetwork h = {0};
        errno = 0;
        check ("layer > 10^6 refused (EINVAL)",
               network_init_sparse (&h, 3, huge, 0) != 0 && errno == EINVAL);
    }

    /* --- v4: brain-inspired dynamics --------------------------- */
    {
        uint16_t layers[MAX_LAYERS] = { 2, 4, 1 };
        CompactNeuralNetwork n = {0};

        if (network_init (&n, 3, layers) != 0)
            {
                perror ("network_init v4");
                return 2;
            }

        /* leaky integration: with tau large, the state accumulates
         * across passes; with dt >= tau the state resets each pass. */
        double s0 = n.state[n.layer_offsets[2]];   /* output neuron */
        float in2[2] = { 1.0f, 1.0f };
        memcpy (n.input_buffer, in2, sizeof in2);
        network_forward (&n);
        double s1 = n.state[n.layer_offsets[2]];
        network_forward (&n);
        double s2 = n.state[n.layer_offsets[2]];
        check ("leaky state accumulates (s0 < s1 < s2)",
               s0 < s1 && s1 < s2);

        /* determinism: same inputs from a fresh net give same output */
        CompactNeuralNetwork m = {0};
        network_init (&m, 3, layers);
        memcpy (m.input_buffer, in2, sizeof in2);
        network_forward (&m);
        network_forward (&m);
        check ("deterministic forward (replay)",
               memcmp (n.output_buffer, m.output_buffer,
                       n.total_neurons * 0 + net_output_size (&n)
                       * sizeof (float)) == 0);

        /* tau command via network_command */
#define CMD(str) network_command (&n, str, strlen (str))
        check ("tau 5.0 accepted", CMD ("tau 5.0") == 0 && n.tau == 5.0);
        check ("tau 0 rejected", CMD ("tau 0") == EINVAL);
        check ("mode rate accepted",
               CMD ("mode rate") == 0 && n.rate_mode);
        check ("mode bogus rejected", CMD ("mode x") == EINVAL);
        check ("energy 10 accepted",
               CMD ("energy 10") == 0 && n.energy_budget == 10.0);
        check ("mod 1.0,2.0,0.5 accepted",
               CMD ("mod 1.0,2.0,0.5") == 0 && n.modulation[1] == 2.0f);
        check ("input timestamps set",
               CMD ("input 1.0,1.0") == 0 && n.last_input_sec > 0);
#undef CMD

        /* rate mode: output = f_max * sigmoid in [0, f_max] */
        network_command (&n, "mode rate", strlen ("mode rate"));
        network_command (&n, "fmax 50", strlen ("fmax 50"));
        memcpy (n.input_buffer, in2, sizeof in2);
        network_forward (&n);
        int rate_ok = 1;
        for (size_t i = 0; i < net_output_size (&n); i++)
            if (n.output_buffer[i] < 0.0f || n.output_buffer[i] > 50.0f)
                rate_ok = 0;
        check ("rate mode output bounded by f_max", rate_ok);

        /* energy fatigue: budget 2 -> third activation has zero gain */
        network_command (&n, "mode prob", strlen ("mode prob"));
        network_command (&n, "energy 2", strlen ("energy 2"));
        network_command (&n, "reset", strlen ("reset"));
        memcpy (n.input_buffer, in2, sizeof in2);
        network_forward (&n);
        float e_after1 = n.energy[n.layer_offsets[2]];
        network_forward (&n);
        network_forward (&n);
        check ("energy depletes with activations",
               e_after1 > n.energy[n.layer_offsets[2]]);

        /* recurrence: topology 2,4,1 rec 4:2 */
        check ("topology with rec accepted",
               network_command (&n, "topology 2,4,1 rec 4:2",
                                strlen ("topology 2,4,1 rec 4:2")) == 0
               && n.rec_src == 1 && n.rec_dst == 1
               && n.total_rec_weights == 16);
        check ("bad rec rejected",
               network_command (&n, "topology 2,4,1 rec 4:9",
                                strlen ("topology 2,4,1 rec 4:9")) == EINVAL);

        /* v4 save/load round-trip preserves dynamics */
        char v4path[] = "/tmp/neuron-v4-test-XXXXXX";
        int vfd = mkstemp (v4path);
        if (vfd >= 0)
            {
                close (vfd);
                remove (v4path);
                network_command (&n, "tau 7.5", strlen ("tau 7.5"));
                network_command (&n, "energy 42", strlen ("energy 42"));
                network_command (&n, "mode rate", strlen ("mode rate"));
                check ("save v4", network_save (&n, v4path));
                CompactNeuralNetwork l = {0};
                check ("load v4", network_load (&l, v4path));
                check ("v4 tau preserved", l.tau == 7.5);
                check ("v4 energy preserved", l.energy_budget == 42.0);
                check ("v4 rate mode preserved", l.rate_mode == true);
                check ("v4 rec preserved",
                       l.total_rec_weights == n.total_rec_weights
                       && l.rec_src == n.rec_src);
                network_free (&l);
                remove (v4path);
            }
        network_free (&n);
        network_free (&m);
    }

    printf ("%s\n", failures ? "SUITE FAIL" : "SUITE OK");
    return failures;
}
