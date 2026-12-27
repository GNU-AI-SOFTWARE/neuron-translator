/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */
/*
 * test_backend.c -- checks the compute-backend switch of the LLM engine.
 *
 * Without CUDA (default build), it verifies that requesting the CUDA
 * backend fails cleanly (ENOTSUP) and that the CPU path still produces
 * correct matvec results.  Built with --with-cuda and run on a GPU host,
 * it additionally runs the same matvec on both backends and requires the
 * results to match within float tolerance.
 */
#include "llm-backend.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
        failures++; \
    } \
} while (0)

static void ref_matvec(const float *x, const float *W,
                       size_t din, size_t dout, float *y)
{
    for (size_t o = 0; o < dout; o++) {
        float s = 0.0f;
        for (size_t i = 0; i < din; i++)
            s += x[i] * W[i * dout + o];
        y[o] = s;
    }
}

int main(void)
{
    const size_t din = 64, dout = 32;
    float *x = malloc(din * sizeof(float));
    float *W = malloc(din * dout * sizeof(float));
    float *y = malloc(dout * sizeof(float));
    float *yref = malloc(dout * sizeof(float));
    for (size_t i = 0; i < din; i++) x[i] = (float)(i % 7) * 0.25f - 0.5f;
    for (size_t i = 0; i < din * dout; i++) W[i] = (float)((i * 31) % 13) * 0.1f - 0.6f;

    /* CPU backend always works. */
    CHECK(llm_set_backend(LLM_BACKEND_CPU) == 0, "set cpu backend");
    CHECK(llm_get_backend() == LLM_BACKEND_CPU, "get cpu backend");
    llm_matvec(x, W, din, dout, y);
    ref_matvec(x, W, din, dout, yref);
    for (size_t o = 0; o < dout; o++)
        CHECK(fabsf(y[o] - yref[o]) < 1e-4f, "cpu matvec matches reference");

    /* CUDA backend: either active (GPU host) or cleanly refused. */
    if (llm_cuda_compiled()) {
        if (llm_set_backend(LLM_BACKEND_CUDA) == 0) {
            CHECK(llm_get_backend() == LLM_BACKEND_CUDA, "cuda backend active");
            CHECK(llm_cuda_device_count() > 0, "cuda device visible");
            llm_matvec(x, W, din, dout, y);
            for (size_t o = 0; o < dout; o++)
                CHECK(fabsf(y[o] - yref[o]) < 1e-3f, "cuda matvec matches cpu");
            llm_set_backend(LLM_BACKEND_CPU);
        } else {
            CHECK(errno == ENOTSUP, "cuda unavailable -> ENOTSUP");
            CHECK(llm_get_backend() == LLM_BACKEND_CPU, "cpu fallback kept");
            printf("note: built with CUDA but no device; CPU fallback OK\n");
        }
    } else {
        CHECK(!llm_cuda_available(), "no cuda in cpu-only build");
        CHECK(llm_set_backend(LLM_BACKEND_CUDA) == -1 && errno == ENOTSUP,
              "cpu-only build refuses cuda");
        printf("note: cpu-only build, cuda correctly refused\n");
    }

    /* HIP backend (AMD): same contract as CUDA. */
    if (llm_hip_compiled()) {
        if (llm_set_backend(LLM_BACKEND_HIP) == 0) {
            CHECK(llm_get_backend() == LLM_BACKEND_HIP, "hip backend active");
            llm_matvec(x, W, din, dout, y);
            for (size_t o = 0; o < dout; o++)
                CHECK(fabsf(y[o] - yref[o]) < 1e-3f, "hip matvec matches cpu");
            llm_set_backend(LLM_BACKEND_CPU);
        } else {
            CHECK(errno == ENOTSUP, "hip unavailable -> ENOTSUP");
        }
    } else {
        CHECK(llm_set_backend(LLM_BACKEND_HIP) == -1 && errno == ENOTSUP,
              "cpu-only build refuses hip");
        printf("note: cpu-only build, hip correctly refused\n");
    }

    /* SYCL backend (Intel oneAPI): same contract as CUDA/HIP. */
    if (llm_sycl_compiled()) {
        if (llm_set_backend(LLM_BACKEND_SYCL) == 0) {
            CHECK(llm_get_backend() == LLM_BACKEND_SYCL, "sycl backend active");
            llm_matvec(x, W, din, dout, y);
            for (size_t o = 0; o < dout; o++)
                CHECK(fabsf(y[o] - yref[o]) < 1e-3f, "sycl matvec matches cpu");
            llm_set_backend(LLM_BACKEND_CPU);
        } else {
            CHECK(errno == ENOTSUP, "sycl unavailable -> ENOTSUP");
        }
    } else {
        CHECK(llm_set_backend(LLM_BACKEND_SYCL) == -1 && errno == ENOTSUP,
              "cpu-only build refuses sycl");
        printf("note: cpu-only build, sycl correctly refused\n");
    }

    free(x); free(W); free(y); free(yref);
    if (failures) {
        fprintf(stderr, "test_backend: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_backend: OK (cuda=%d/%d, hip=%d/%d, sycl=%d/%d)\n",
           llm_cuda_compiled(), llm_cuda_device_count(),
           llm_hip_compiled(), llm_hip_device_count(),
           llm_sycl_compiled(), llm_sycl_device_count());
    return 0;
}
