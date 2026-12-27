/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */
/*
 * llm-cuda.cu -- CUDA backend for the LLM forward pass (GNU-AI).
 *
 * Only compiled when configure runs with --with-cuda (nvcc present).
 * Provides the two hot kernels used by llm-backend.c:
 *   - llm_cuda_matvec       : y = x @ W, W stored [din][dout] row-major
 *                             (same layout as the CPU matvec in llm.c)
 *   - llm_cuda_attn_scores  : att[t][s] = scale * <Q[t], K[s]>
 *
 * Device buffers are allocated once and grown on demand (a single
 * workspace reused across calls); all host<->device copies are
 * synchronous for determinism and simplicity.
 */
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {

int llm_cuda_init(void);
int llm_cuda_devices(void);
void llm_cuda_matvec(const float *x, const float *W,
                     size_t din, size_t dout, float *y);
void llm_cuda_attn_scores(const float *Q, const float *K, float *att,
                          size_t n, size_t dhead, float scale);

}

static int g_device = -1;
static int g_ndevices = 0;
static float *d_x = nullptr, *d_W = nullptr, *d_y = nullptr;
static float *d_Q = nullptr, *d_K = nullptr, *d_att = nullptr;
static size_t cap_mat = 0, cap_att = 0;   /* floats allocated */

extern "C" int llm_cuda_init(void)
{
    if (g_device >= 0)
        return 0;
    cudaError_t e = cudaGetDeviceCount(&g_ndevices);
    if (e != cudaSuccess || g_ndevices <= 0) {
        g_ndevices = 0;
        return -1;
    }
    e = cudaSetDevice(0);
    if (e != cudaSuccess)
        return -1;
    g_device = 0;
    return 0;
}

extern "C" int llm_cuda_devices(void)
{
    if (g_ndevices == 0)
        llm_cuda_init();
    return g_ndevices;
}

static cudaError_t grow(float **buf, size_t *cap, size_t need)
{
    if (need <= *cap)
        return cudaSuccess;
    if (*buf)
        cudaFree(*buf);
    size_t c = *cap ? *cap : 1024 * 1024;
    while (c < need)
        c *= 2;
    cudaError_t e = cudaMalloc(buf, c * sizeof(float));
    if (e == cudaSuccess)
        *cap = c;
    return e;
}

/* One thread per output element o: y[o] = sum_i x[i] * W[i*dout + o].
 * Consecutive threads read consecutive W columns -> coalesced. */
__global__ void matvec_kernel(const float *x, const float *W,
                              size_t din, size_t dout, float *y)
{
    size_t o = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (o >= dout)
        return;
    float s = 0.0f;
    for (size_t i = 0; i < din; i++)
        s += x[i] * W[i * dout + o];
    y[o] = s;
}

/* One thread per (t, s) pair: att[t*n+s] = scale * <Q row t, K row s>. */
__global__ void attn_scores_kernel(const float *Q, const float *K,
                                   float *att, size_t n, size_t dhead,
                                   float scale)
{
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t total = n * n;
    if (idx >= total)
        return;
    size_t t = idx / n, s = idx % n;
    float dot = 0.0f;
    for (size_t d = 0; d < dhead; d++)
        dot += Q[t * dhead + d] * K[s * dhead + d];
    att[idx] = dot * scale;
}

extern "C" void llm_cuda_matvec(const float *x, const float *W,
                               size_t din, size_t dout, float *y)
{
    if (llm_cuda_init() != 0) {           /* no device: should not happen
                                            * when the backend was selected */
        return;
    }
    size_t need_x = din, need_W = din * dout, need_y = dout;
    if (grow(&d_x, &cap_mat, need_x) != cudaSuccess ||
        grow(&d_W, &cap_mat, need_W) != cudaSuccess ||
        grow(&d_y, &cap_mat, need_y) != cudaSuccess)
        return;
    cudaMemcpy(d_x, x, need_x * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W, need_W * sizeof(float), cudaMemcpyHostToDevice);
    int threads = 256;
    int blocks = (int)((dout + threads - 1) / threads);
    matvec_kernel<<<blocks, threads>>>(d_x, d_W, din, dout, d_y);
    cudaMemcpy(y, d_y, need_y * sizeof(float), cudaMemcpyDeviceToHost);
}

extern "C" void llm_cuda_attn_scores(const float *Q, const float *K,
                                    float *att, size_t n, size_t dhead,
                                    float scale)
{
    if (llm_cuda_init() != 0)
        return;
    size_t need_qk = n * dhead, need_att = n * n;
    if (grow(&d_Q, &cap_att, need_qk) != cudaSuccess ||
        grow(&d_K, &cap_att, need_qk) != cudaSuccess ||
        grow(&d_att, &cap_att, need_att) != cudaSuccess)
        return;
    cudaMemcpy(d_Q, Q, need_qk * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, K, need_qk * sizeof(float), cudaMemcpyHostToDevice);
    int threads = 256;
    size_t total = n * n;
    int blocks = (int)((total + threads - 1) / threads);
    attn_scores_kernel<<<blocks, threads>>>(d_Q, d_K, d_att, n, dhead, scale);
    cudaMemcpy(att, d_att, need_att * sizeof(float), cudaMemcpyDeviceToHost);
}
