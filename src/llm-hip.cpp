/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */
/*
 * llm-hip.cpp -- HIP (AMD ROCm) backend for the LLM forward pass.
 *
 * Mirror of llm-cuda.cu for AMD GPUs: same kernels, hip* runtime API.
 * Only compiled when configure runs with --with-hip (hipcc present).
 * The CUDA source can be converted automatically with hipify; this
 * file is the hand-maintained equivalent.
 */
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {

int llm_hip_init(void);
int llm_hip_devices(void);
void llm_hip_matvec(const float *x, const float *W,
                    size_t din, size_t dout, float *y);
void llm_hip_attn_scores(const float *Q, const float *K, float *att,
                         size_t n, size_t dhead, float scale);

}

static int g_device = -1;
static int g_ndevices = 0;
static float *d_x = nullptr, *d_W = nullptr, *d_y = nullptr;
static float *d_Q = nullptr, *d_K = nullptr, *d_att = nullptr;
static size_t cap_mat = 0, cap_att = 0;

extern "C" int llm_hip_init(void)
{
    if (g_device >= 0)
        return 0;
    hipError_t e = hipGetDeviceCount(&g_ndevices);
    if (e != hipSuccess || g_ndevices <= 0) {
        g_ndevices = 0;
        return -1;
    }
    e = hipSetDevice(0);
    if (e != hipSuccess)
        return -1;
    g_device = 0;
    return 0;
}

extern "C" int llm_hip_devices(void)
{
    if (g_ndevices == 0)
        llm_hip_init();
    return g_ndevices;
}

static hipError_t grow(float **buf, size_t *cap, size_t need)
{
    if (need <= *cap)
        return hipSuccess;
    if (*buf)
        hipFree(*buf);
    size_t c = *cap ? *cap : 1024 * 1024;
    while (c < need)
        c *= 2;
    hipError_t e = hipMalloc(buf, c * sizeof(float));
    if (e == hipSuccess)
        *cap = c;
    return e;
}

/* One thread per output element o: y[o] = sum_i x[i] * W[i*dout + o]. */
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

extern "C" void llm_hip_matvec(const float *x, const float *W,
                              size_t din, size_t dout, float *y)
{
    if (llm_hip_init() != 0)
        return;
    size_t need_x = din, need_W = din * dout, need_y = dout;
    if (grow(&d_x, &cap_mat, need_x) != hipSuccess ||
        grow(&d_W, &cap_mat, need_W) != hipSuccess ||
        grow(&d_y, &cap_mat, need_y) != hipSuccess)
        return;
    hipMemcpy(d_x, x, need_x * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_W, W, need_W * sizeof(float), hipMemcpyHostToDevice);
    int threads = 256;
    int blocks = (int)((dout + threads - 1) / threads);
    hipLaunchKernelGGL(matvec_kernel, blocks, threads, 0, 0,
                       d_x, d_W, din, dout, d_y);
    hipMemcpy(y, d_y, need_y * sizeof(float), hipMemcpyDeviceToHost);
}

extern "C" void llm_hip_attn_scores(const float *Q, const float *K,
                                   float *att, size_t n, size_t dhead,
                                   float scale)
{
    if (llm_hip_init() != 0)
        return;
    size_t need_qk = n * dhead, need_att = n * n;
    if (grow(&d_Q, &cap_att, need_qk) != hipSuccess ||
        grow(&d_K, &cap_att, need_qk) != hipSuccess ||
        grow(&d_att, &cap_att, need_att) != hipSuccess)
        return;
    hipMemcpy(d_Q, Q, need_qk * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_K, K, need_qk * sizeof(float), hipMemcpyHostToDevice);
    int threads = 256;
    size_t total = n * n;
    int blocks = (int)((total + threads - 1) / threads);
    hipLaunchKernelGGL(attn_scores_kernel, blocks, threads, 0, 0,
                       d_Q, d_K, d_att, n, dhead, scale);
    hipMemcpy(att, d_att, need_att * sizeof(float), hipMemcpyDeviceToHost);
}
