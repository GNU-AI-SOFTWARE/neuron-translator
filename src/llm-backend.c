/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */
/*
 * llm-backend.c -- portable backend dispatch for the LLM forward pass.
 *
 * The CPU reference implementations live here (same math as the original
 * static helpers of llm.c); when the binary is built with --with-cuda
 * (HAVE_CUDA) and llm_set_backend(LLM_BACKEND_CUDA) succeeds, the hot
 * wrappers call into llm-cuda.cu instead.
 */
#include "llm-backend.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_CUDA
/* Implemented in llm-cuda.cu (compiled by nvcc). */
int llm_cuda_init(void);
void llm_cuda_matvec(const float *x, const float *W,
                     size_t din, size_t dout, float *y);
void llm_cuda_attn_scores(const float *Q, const float *K, float *att,
                          size_t n, size_t dhead, float scale);
#endif

#ifdef HAVE_HIP
/* Implemented in llm-hip.cpp (compiled by hipcc). */
int llm_hip_init(void);
int llm_hip_devices(void);
void llm_hip_matvec(const float *x, const float *W,
                    size_t din, size_t dout, float *y);
void llm_hip_attn_scores(const float *Q, const float *K, float *att,
                          size_t n, size_t dhead, float scale);
#endif

#ifdef HAVE_SYCL
/* Implemented in llm-sycl.sycl (compiled by icpx -fsycl). */
int llm_sycl_init(void);
int llm_sycl_devices(void);
void llm_sycl_matvec(const float *x, const float *W,
                     size_t din, size_t dout, float *y);
void llm_sycl_attn_scores(const float *Q, const float *K, float *att,
                           size_t n, size_t dhead, float scale);
#endif

static llm_backend_t current_backend = LLM_BACKEND_CPU;

/* --- CPU reference implementations (identical math to llm.c) -------- */

static void matvec_cpu(const float *x, const float *W,
                       size_t din, size_t dout, float *y)
{
    for (size_t o = 0; o < dout; o++) {
        float s = 0.0f;
        for (size_t i = 0; i < din; i++)
            s += x[i] * W[i * dout + o];
        y[o] = s;
    }
}

static void attn_scores_cpu(const float *Q, const float *K, float *att,
                            size_t n, size_t dhead, float scale)
{
    for (size_t t = 0; t < n; t++)
        for (size_t s = 0; s < n; s++) {
            float dot = 0.0f;
            for (size_t d = 0; d < dhead; d++)
                dot += Q[t * dhead + d] * K[s * dhead + d];
            att[t * n + s] = dot * scale;
        }
}

/* --- public API ------------------------------------------------------- */

bool llm_cuda_compiled(void)
{
#ifdef HAVE_CUDA
    return true;
#else
    return false;
#endif
}

bool llm_cuda_available(void)
{
#ifdef HAVE_CUDA
    return llm_cuda_init() == 0;
#else
    return false;
#endif
}

bool llm_hip_compiled(void)
{
#ifdef HAVE_HIP
    return true;
#else
    return false;
#endif
}

bool llm_hip_available(void)
{
#ifdef HAVE_HIP
    return llm_hip_init() == 0;
#else
    return false;
#endif
}

int llm_hip_device_count(void)
{
#ifdef HAVE_HIP
    if (llm_hip_init() != 0)
        return 0;
    return llm_hip_devices();
#else
    return 0;
#endif
}

bool llm_sycl_compiled(void)
{
#ifdef HAVE_SYCL
    return true;
#else
    return false;
#endif
}

bool llm_sycl_available(void)
{
#ifdef HAVE_SYCL
    return llm_sycl_init() == 0;
#else
    return false;
#endif
}

int llm_sycl_device_count(void)
{
#ifdef HAVE_SYCL
    if (llm_sycl_init() != 0)
        return 0;
    return llm_sycl_devices();
#else
    return 0;
#endif
}

int llm_cuda_device_count(void)
{
#ifdef HAVE_CUDA
    if (llm_cuda_init() != 0)
        return 0;
    int n = 0;
    /* llm_cuda_init() cached the count; ask the runtime again cheaply. */
    extern int llm_cuda_devices(void);
    n = llm_cuda_devices();
    return n;
#else
    return 0;
#endif
}

int llm_set_backend(llm_backend_t b)
{
    if (b == LLM_BACKEND_CUDA) {
#ifdef HAVE_CUDA
        if (llm_cuda_init() != 0) {
            errno = ENOTSUP;
            return -1;
        }
        current_backend = LLM_BACKEND_CUDA;
        return 0;
#else
        errno = ENOTSUP;   /* built without --with-cuda */
        return -1;
#endif
    }
    if (b == LLM_BACKEND_HIP) {
#ifdef HAVE_HIP
        if (llm_hip_init() != 0) {
            errno = ENOTSUP;
            return -1;
        }
        current_backend = LLM_BACKEND_HIP;
        return 0;
#else
        errno = ENOTSUP;   /* built without --with-hip */
        return -1;
#endif
    }
    if (b == LLM_BACKEND_SYCL) {
#ifdef HAVE_SYCL
        if (llm_sycl_init() != 0) {
            errno = ENOTSUP;
            return -1;
        }
        current_backend = LLM_BACKEND_SYCL;
        return 0;
#else
        errno = ENOTSUP;   /* built without --with-sycl */
        return -1;
#endif
    }
    current_backend = LLM_BACKEND_CPU;
    return 0;
}

llm_backend_t llm_get_backend(void)
{
    return current_backend;
}

void llm_matvec(const float *x, const float *W,
                size_t din, size_t dout, float *y)
{
#ifdef HAVE_CUDA
    if (current_backend == LLM_BACKEND_CUDA) {
        llm_cuda_matvec(x, W, din, dout, y);
        return;
    }
#endif
#ifdef HAVE_HIP
    if (current_backend == LLM_BACKEND_HIP) {
        llm_hip_matvec(x, W, din, dout, y);
        return;
    }
#endif
#ifdef HAVE_SYCL
    if (current_backend == LLM_BACKEND_SYCL) {
        llm_sycl_matvec(x, W, din, dout, y);
        return;
    }
#endif
    matvec_cpu(x, W, din, dout, y);
}

void llm_attn_scores(const float *Q, const float *K, float *att,
                     size_t n, size_t dhead, float scale)
{
#ifdef HAVE_CUDA
    if (current_backend == LLM_BACKEND_CUDA) {
        llm_cuda_attn_scores(Q, K, att, n, dhead, scale);
        return;
    }
#endif
#ifdef HAVE_HIP
    if (current_backend == LLM_BACKEND_HIP) {
        llm_hip_attn_scores(Q, K, att, n, dhead, scale);
        return;
    }
#endif
#ifdef HAVE_SYCL
    if (current_backend == LLM_BACKEND_SYCL) {
        llm_sycl_attn_scores(Q, K, att, n, dhead, scale);
        return;
    }
#endif
    attn_scores_cpu(Q, K, att, n, dhead, scale);
}
