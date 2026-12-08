/* SPDX-License-Identifier: GPL-3.0-or-later
 * SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */

/*
 * test_llm.c — conformance tests of the generative LLM core (llm.c).
 *
 * The .llm format and the autoregressive contract are pinned down:
 *
 *   - byte tokenizer round-trips UTF-8 as bytes, skips control tokens;
 *   - init is deterministic (same seeding rule as neuron.c);
 *   - the manual backprop matches a numerical gradient check on a
 *     spread of parameters (embeddings, attention, FFN, head, norms);
 *   - SGD training really lowers the next-token loss and the model
 *     then completes a learned periodic pattern (argmax generation);
 *   - generation is deterministic for a fixed seed/temperature;
 *   - save / load round-trips the weights, and a forged version is
 *     rejected with errno EINVAL.
 *
 * Pure C23/POSIX + libm: no Hurd, no trivfs — runs on any system.
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <unistd.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm.h"
#include "sha256.h"

static int failures = 0;

static void check (const char *name, int ok)
{
    printf ("%s: %s\n", name, ok ? "OK" : "FAIL");
    if (!ok)
        failures++;
}

/* Numerical gradient of llm_loss at params[i], by central difference. */
static double num_grad (LlmModel *m, const uint16_t *ids, size_t n,
                        size_t i, double eps)
{
    double save = m->params[i];
    m->params[i] = (float) (save + eps);
    double l1 = llm_loss (m, ids, n);
    m->params[i] = (float) (save - eps);
    double l2 = llm_loss (m, ids, n);
    m->params[i] = (float) save;
    return (l1 - l2) / (2.0 * eps);
}

int main (void)
{
    /* --- Tokenizer round-trip (UTF-8 passes as bytes) --------- */
    {
        const char *text = "r\xc3\xa9sum\xc3\xa9 abc";  /* "résumé abc" */
        uint16_t ids[64];
        size_t n = llm_tokenize (text, ids, 64);
        char back[64];
        size_t w = llm_detokenize (ids, n, back, sizeof back);
        check ("tokenize length", n == strlen (text));
        check ("tokenize/detokenize round-trip",
               w == n && memcmp (back, text, n) == 0);
        uint16_t ctrl[3] = { LLM_TOK_BOS, 'a', LLM_TOK_EOS };
        char out[8];
        llm_detokenize (ctrl, 3, out, sizeof out);
        check ("control tokens skipped", strcmp (out, "a") == 0);
        check ("tokenize truncates to max_ids",
               llm_tokenize (text, ids, 4) == 4);
    }

    /* --- Deterministic init ------------------------------------ */
    LlmModel a = {0}, b = {0};
    if (llm_init (&a) != 0 || llm_init (&b) != 0)
        {
            perror ("llm_init");
            return 2;
        }
    check ("deterministic init",
           memcmp (a.params, b.params,
                   LLM_PARAM_FLOATS * sizeof (float)) == 0);

    /* --- Forward is deterministic, loss is finite -------------- */
    const char *corpus = "abcdefghabcdefghabcdefghabcdefghabcdefgh"
                         "abcdefghabcdefghabcdefghabcdefghabcdefgh";
    uint16_t ids[128];
    size_t n = llm_tokenize (corpus, ids, 128);
    double l1 = llm_loss (&a, ids, n);
    double l2 = llm_loss (&a, ids, n);
    check ("loss finite", l1 > 0.0 && l1 < 100.0);
    check ("forward deterministic", l1 == l2);

    /* --- Gradient check: manual backprop vs central difference -- */
    {
        LlmLayout l = llm_layout ();
        /* llm_backward is static: one train step with lr 0 fills grads
         * (backward runs) while leaving the parameters untouched. */
        LlmModel g = {0};
        if (llm_init (&g) != 0)
            return 2;
        memcpy (g.params, a.params, LLM_PARAM_FLOATS * sizeof (float));
        double last = llm_train (&g, ids, n, 1, 0.0);
        check ("zero-lr train returns window loss", last > 0.0);
        /* grads of g are the analytic gradients of the last window;
         * probe a spread across every parameter group */
        size_t idx[8];
        idx[0] = l.tok_emb + 3 * LLM_D_MODEL + 1;
        idx[1] = l.pos_emb + 4 * LLM_D_MODEL + 2;
        idx[2] = l.block + 0 * LLM_BLOCK_FLOATS + 10;             /* ln1g */
        idx[3] = l.block + 0 * LLM_BLOCK_FLOATS + 40 + 5 * LLM_D_MODEL + 6; /* Wq */
        idx[4] = l.block + 1 * LLM_BLOCK_FLOATS + 4000;            /* W2 area */
        idx[5] = l.lnf_g + 9;
        idx[6] = l.head_w + (size_t)'d' * LLM_D_MODEL + 11;
        idx[7] = l.head_b + (size_t)'d';
        int ok = 1;
        for (int k = 0; k < 8; k++)
          {
            double gn = num_grad (&g, ids, n, idx[k], 1e-3);
            double ga = g.grads[idx[k]];
            double denom = fabs (gn) + fabs (ga) + 1e-6;
            /* unused vocab rows carry ~1e-6 grads: float32 noise dominates
             * the relative test, so require an absolute floor there */
            double tol = denom > 1e-3 ? 0.10 : 0.0;
            if (fabs (gn - ga) / denom > tol && fabs (gn - ga) > 1e-4)
              {
                printf ("  grad mismatch at %zu: num=%.6f analytic=%.6f\n",
                        idx[k], gn, ga);
                ok = 0;
              }
          }
        check ("backprop matches numerical gradient", ok);
        llm_free (&g);
    }

    /* --- Training lowers the loss and teaches the pattern ------ */
    {
        double loss0 = llm_loss (&a, ids, n);
        llm_train (&a, ids, n, 400, 0.05);
        double loss1 = llm_loss (&a, ids, n);
        printf ("  loss before=%.4f after=%.4f\n", loss0, loss1);
        check ("training lowers the loss", loss1 < loss0 * 0.7);

        char out[64];
        size_t w = llm_generate (&a, "abc", out, sizeof out, 8, 0.0, 1);
        check ("argmax generation continues the pattern",
               w >= 1 && out[0] == 'd');
    }

    /* --- Sampling is deterministic for a fixed seed ----------- */
    {
        char o1[64], o2[64];
        llm_generate (&a, "ab", o1, sizeof o1, 12, 0.8, 42);
        llm_generate (&a, "ab", o2, sizeof o2, 12, 0.8, 42);
        check ("sampled generation deterministic per seed",
               strcmp (o1, o2) == 0);
    }

    /* --- save / load round-trip -------------------------------- */
    {
        const char *path = "test-llm.llm";
        check ("llm save", llm_save (&a, path) == 0);
        LlmModel c = {0};
        check ("llm load", llm_load (&c, path) == 0);
        check ("weights round-trip",
               memcmp (a.params, c.params,
                       LLM_PARAM_FLOATS * sizeof (float)) == 0);
        char o1[64], o2[64];
        llm_generate (&a, "ab", o1, sizeof o1, 12, 0.0, 1);
        llm_generate (&c, "ab", o2, sizeof o2, 12, 0.0, 1);
        check ("generation identical after load", strcmp (o1, o2) == 0);

        /* forged version must be rejected, errno EINVAL */
        FILE *fp = fopen (path, "r+b");
        if (!fp)
            return 2;
        uint32_t forged = 99u;
        fseek (fp, 4, SEEK_SET);
        fwrite (&forged, sizeof forged, 1, fp);
        fclose (fp);
        LlmModel d = {0};
        errno = 0;
        check ("forged version rejected",
               llm_load (&d, path) != 0 && errno == EINVAL);
        llm_free (&c);
        llm_free (&d);
        remove (path);
    }


    /* --- Phase 1.1: BPE tokenizer ------------------------------ */
    {
        const char *corpus =
            "the cat sat on the mat the cat sat on the mat "
            "the dog sat on the log the dog sat on the log ";
        uint16_t ma[LLM_BPE_MAX_MERGES], mb[LLM_BPE_MAX_MERGES];
        size_t nm = 0;
        check ("bpe train ok",
               llm_bpe_train (corpus, strlen (corpus), ma, mb, 64, &nm) == 0
               && nm > 4);
        check ("bpe install ok", llm_bpe_install (&a, ma, mb, nm) == 0);
        check ("bpe merges stored", a.n_merges == nm);
        uint16_t enc[256];
        size_t ne = llm_encode (&a, "the cat sat", enc, 256);
        check ("bpe encode compresses", ne > 0 && ne < 11);
        char dec[256];
        llm_decode (&a, enc, ne, dec, sizeof dec);
        check ("bpe round-trip", strcmp (dec, "the cat sat") == 0);
    }

    /* --- Phase 1.1: KV-cache incremental == full forward ------- */
    {
        LlmModel k = {0};
        if (llm_init (&k) != 0)
            return 2;
        const char *text = "abcdefghabcdefghabcdefgh";
        uint16_t ids[64];
        size_t n = llm_tokenize (text, ids, 64);
        static float fullrow[LLM_VOCAB];
        llm_forward (&k, ids, n);
        float *row = llm_probs_row (&k, n - 1);
        for (size_t v = 0; v < LLM_VOCAB; v++)
            fullrow[v] = row[v];
        llm_kv_reset (&k);
        for (size_t i = 0; i < n; i++)
            llm_forward_step (&k, ids[i], i);
        float *inc = llm_probs_row (&k, 0);
        double maxd = 0.0;
        for (size_t v = 0; v < LLM_VOCAB; v++) {
            double d = fabs ((double)fullrow[v] - (double)inc[v]);
            if (d > maxd)
                maxd = d;
        }
        printf ("  kv-cache vs full forward: max diff %.3g\n", maxd);
        check ("kv-cache matches full forward (1e-5)", maxd < 1e-5);
        check ("kv_len tracked", k.kv_len == n);
        llm_free (&k);
    }

    /* --- Phase 1.1: top-k / top-p sampling + 4k context -------- */
    {
        LlmModel t = {0};
        if (llm_init (&t) != 0)
            return 2;
        char out[256];
        /* top_k = 1 with temperature > 0 must equal argmax */
        size_t w1 = llm_generate_ex (&t, "abc", out, sizeof out, 8,
                                     0.8, 1, 1.0, 7);
        char o2[256];
        size_t w2 = llm_generate_ex (&t, "abc", o2, sizeof o2, 8,
                                     0.0, 0, 1.0, 1);
        check ("top_k=1 == argmax", w1 == w2 && strcmp (out, o2) == 0);
        /* 4k context: feed a long prompt, generate without crash */
        static char big[3000];
        memset (big, 'x', sizeof big - 1);
        big[sizeof big - 1] = '\0';
        size_t w3 = llm_generate_ex (&t, big, out, sizeof out, 16,
                                     0.0, 0, 1.0, 1);
        check ("4k context generation", t.kv_len > 2000);
        (void) w3;
        /* nucleus sampling stays deterministic per seed */
        char p1[256], p2[256];
        llm_generate_ex (&t, "ab", p1, sizeof p1, 12, 0.9, 0, 0.9, 42);
        llm_generate_ex (&t, "ab", p2, sizeof p2, 12, 0.9, 0, 0.9, 42);
        check ("top-p sampling deterministic per seed",
               strcmp (p1, p2) == 0);
        llm_free (&t);
    }

    /* --- Phase 1.1: .llm v2 round-trips the BPE table ---------- */
    {
        const char *path = "test-llm-v2.llm";
        const char *corpus = "abababababab cdcdcdcd cdcd";
        uint16_t ma[LLM_BPE_MAX_MERGES], mb[LLM_BPE_MAX_MERGES];
        size_t nm = 0;
        llm_bpe_train (corpus, strlen (corpus), ma, mb, 16, &nm);
        LlmModel v = {0};
        if (llm_init (&v) != 0)
            return 2;
        llm_bpe_install (&v, ma, mb, nm);
        check ("v2 save", llm_save (&v, path) == 0);
        LlmModel w = {0};
        check ("v2 load", llm_load (&w, path) == 0);
        check ("v2 merges round-trip", w.n_merges == nm
               && memcmp (w.bpe_a, ma, nm * sizeof (uint16_t)) == 0);
        uint16_t e1[64], e2[64];
        size_t n1 = llm_encode (&v, "abcd", e1, 64);
        size_t n2 = llm_encode (&w, "abcd", e2, 64);
        check ("v2 encode identical after load",
               n1 == n2 && memcmp (e1, e2, n1 * sizeof (uint16_t)) == 0);
        llm_free (&v);
        llm_free (&w);
        remove (path);
    }


    /* --- Phase 1.4: SHA-256 known vector ------------------------ */
    {
        uint8_t d[SHA256_DIGEST_SIZE];
        sha256("abc", 3, d);
        static const uint8_t want[SHA256_DIGEST_SIZE] = {
            0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,
            0x5d,0xae,0x22,0x23,0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,
            0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad };
        check ("sha256(abc) FIPS vector", memcmp(d, want, 32) == 0);
    }

    /* --- Phase 1.4: .llm v3 sealed + transactional -------------- */
    {
        const char *path = "test-llm-v3.llm";
        LlmModel v = {0};
        if (llm_init (&v) != 0)
            return 2;
        const char *corpus = "abababab cdcdcdcd abab cdcd abab";
        uint16_t ids[128];
        size_t n = llm_tokenize (corpus, ids, 128);
        llm_train (&v, ids, n, 3, 0.05);      /* sets traininfo */
        check ("traininfo recorded", v.has_train_info
               && v.train_epochs == 3 && v.train_lr == 0.05);
        check ("v3 save", llm_save (&v, path) == 0);
        LlmModel w = {0};
        check ("v3 load", llm_load (&w, path) == 0);
        check ("v3 traininfo round-trip", w.has_train_info
               && w.train_epochs == 3 && w.train_lr == 0.05
               && w.train_loss == v.train_loss);
        check ("v3 params round-trip",
               memcmp (v.params, w.params,
                       LLM_PARAM_FLOATS * sizeof (float)) == 0);

        /* corrupted payload byte -> EINVAL, model untouched */
        {
            long sz;
            FILE *fp = fopen (path, "r+b");
            fseek (fp, 0, SEEK_END); sz = ftell (fp);
            fseek (fp, 100, SEEK_SET);        /* inside params */
            int c = fgetc (fp);
            fseek (fp, 100, SEEK_SET);
            fputc (c ^ 0xFF, fp);
            fclose (fp);
            LlmModel before = {0};
            llm_init (&before);
            memcpy (before.params, w.params,
                    LLM_PARAM_FLOATS * sizeof (float));
            LlmModel t = {0};
            llm_init (&t);
            memcpy (t.params, w.params, LLM_PARAM_FLOATS * sizeof (float));
            errno = 0;
            int rc = llm_load (&t, path);
            check ("v3 corrupted checksum rejected EINVAL",
                   rc != 0 && errno == EINVAL);
            check ("v3 transactional: model untouched on error",
                   memcmp (t.params, before.params,
                           LLM_PARAM_FLOATS * sizeof (float)) == 0);
            llm_free (&before);
            llm_free (&t);
            /* restore the good file */
            remove (path);
            llm_save (&v, path);
            (void) sz;
        }

        /* truncated file -> EIO, model untouched */
        {
            FILE *fp = fopen (path, "r+b");
            ftruncate (fileno (fp), 1000);
            fclose (fp);
            LlmModel t = {0};
            llm_init (&t);
            memcpy (t.params, w.params, LLM_PARAM_FLOATS * sizeof (float));
            errno = 0;
            int rc = llm_load (&t, path);
            check ("v3 truncated rejected", rc != 0
                   && (errno == EIO || errno == EINVAL));
            check ("v3 truncated: model untouched",
                   memcmp (t.params, w.params,
                           LLM_PARAM_FLOATS * sizeof (float)) == 0);
            llm_free (&t);
        }

        /* legacy v1 (bytes only, 3-word header) still loads */
        {
            const char *p1 = "test-llm-v1.llm";
            FILE *fp = fopen (p1, "wb");
            uint32_t h[3] = { LLM_FILE_MAGIC, 1u, LLM_PARAM_FLOATS };
            fwrite (h, sizeof h, 1, fp);
            fwrite (v.params, sizeof (float), LLM_PARAM_FLOATS, fp);
            fclose (fp);
            LlmModel l1 = {0};
            check ("v1 legacy load", llm_load (&l1, p1) == 0
                   && l1.n_merges == 0
                   && memcmp (l1.params, v.params,
                              LLM_PARAM_FLOATS * sizeof (float)) == 0);
            llm_free (&l1);
            remove (p1);
        }

        /* legacy v2 (4-word header + merges, no checksum) loads */
        {
            const char *p2 = "test-llm-v2legacy.llm";
            uint16_t ma[4] = { 'a', 'b', 'c', 'd' };
            uint16_t mb[4] = { 'b', 'c', 'd', 'e' };
            llm_bpe_install (&v, ma, mb, 4);
            FILE *fp = fopen (p2, "wb");
            uint32_t h[4] = { LLM_FILE_MAGIC, 2u, LLM_PARAM_FLOATS, 4u };
            fwrite (h, sizeof h, 1, fp);
            fwrite (v.params, sizeof (float), LLM_PARAM_FLOATS, fp);
            fwrite (ma, sizeof (uint16_t), 4, fp);
            fwrite (mb, sizeof (uint16_t), 4, fp);
            fclose (fp);
            LlmModel l2 = {0};
            check ("v2 legacy load", llm_load (&l2, p2) == 0
                   && l2.n_merges == 4);
            llm_free (&l2);
            remove (p2);
        }

        llm_free (&v);
        llm_free (&w);
        remove (path);
    }

    /* --- Phase 1.5: pipeline split == full forward -------------- */
    {
        LlmModel p = {0};
        if (llm_init (&p) != 0)
            return 2;
        const char *text = "abcdefghabcdefghabcdefgh";
        uint16_t ids[64];
        size_t n = llm_tokenize (text, ids, 64);
        /* full decode */
        static float full[LLM_VOCAB];
        llm_kv_reset (&p);
        for (size_t i = 0; i < n; i++)
            llm_forward_step (&p, ids[i], i);
        float *row = llm_probs_row (&p, 0);
        for (size_t v = 0; v < LLM_VOCAB; v++)
            full[v] = row[v];
        /* pipeline: block 0 on "shard 1", block 1 + head on "shard 2" */
        LlmModel s1 = {0}, s2 = {0};
        llm_init (&s1);
        llm_init (&s2);
        memcpy (s1.params, p.params, LLM_PARAM_FLOATS * sizeof (float));
        memcpy (s2.params, p.params, LLM_PARAM_FLOATS * sizeof (float));
        llm_slice (&s1, 0, 0);
        llm_slice (&s2, 1, LLM_BLOCKS - 1);
        for (size_t i = 0; i < n; i++) {
            llm_forward_step_x (&s1, NULL, ids[i], i);
            float *h = llm_hidden_row (&s1);
            float xin[LLM_D_MODEL];
            for (size_t d = 0; d < LLM_D_MODEL; d++)
                xin[d] = h[d];
            llm_forward_step_x (&s2, xin, 0, i);
        }
        float *prow = llm_probs_row (&s2, 0);
        double maxd = 0.0;
        for (size_t v = 0; v < LLM_VOCAB; v++) {
            double d = fabs ((double)full[v] - (double)prow[v]);
            if (d > maxd)
                maxd = d;
        }
        printf ("  pipeline vs full: max diff %.3g\n", maxd);
        check ("pipeline split matches full forward (1e-6)", maxd < 1e-6);
        llm_free (&p);
        llm_free (&s1);
        llm_free (&s2);
    }

    llm_free (&a);
    llm_free (&b);

    printf ("%s\n", failures ? "SUITE FAIL" : "SUITE OK");
    return failures;
}
