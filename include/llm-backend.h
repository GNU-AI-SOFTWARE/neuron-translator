/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */
/*
 * llm-backend.h -- compute backend selection for the LLM engine.
 *
 * The forward pass of llm.c is dominated by matrix-vector products
 * (attention projections Q/K/V/O and the feed-forward layers).  This header
 * exposes a tiny backend switch: the portable CPU implementation is always
 * available; when the translator is built with --with-cuda and a CUDA
 * device is present at runtime, the hot paths are dispatched to the GPU.
 */
#ifndef LLM_BACKEND_H
#define LLM_BACKEND_H

#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LLM_BACKEND_CPU = 0,
    LLM_BACKEND_CUDA = 1,
    LLM_BACKEND_HIP = 2,     /* AMD GPUs via ROCm/HIP */
    LLM_BACKEND_SYCL = 3     /* Intel GPUs via oneAPI SYCL (DPC++) */
} llm_backend_t;

/* Select the backend used by the llm forward pass.
 * Returns 0 on success, -1 (errno = ENOTSUP) if the requested backend
 * is not compiled in or no device is available; the CPU backend is then
 * kept. */
int llm_set_backend(llm_backend_t b);

/* Current backend. */
llm_backend_t llm_get_backend(void);

/* True when the binary was built with CUDA support (HAVE_CUDA).
 * True when the binary was built with HIP/ROCm support (HAVE_HIP). */
bool llm_hip_compiled(void);
bool llm_hip_available(void);
int llm_hip_device_count(void);
bool llm_sycl_compiled(void);
bool llm_sycl_available(void);
int llm_sycl_device_count(void);
bool llm_cuda_compiled(void);

/* True when a CUDA device is usable at runtime. */
bool llm_cuda_available(void);

/* Number of visible CUDA devices (0 when built without CUDA). */
int llm_cuda_device_count(void);

/* Dispatch wrappers used by llm.c's hot path.  They fall back to the
 * CPU implementation when the CUDA backend is not active. */
void llm_matvec(const float *x, const float *W,
                size_t din, size_t dout, float *y);

/* att[t][s] = scale * sum_d Q[t][d] * K[s][d]  (causal masking is applied
 * by the caller, as on CPU). */
void llm_attn_scores(const float *Q, const float *K, float *att,
                     size_t n, size_t dhead, float scale);

#ifdef __cplusplus
}
#endif

#endif /* LLM_BACKEND_H */
