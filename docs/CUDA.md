# GPU backends (CUDA / HIP / SYCL) for the GNU-AI LLM engine

The `neuron-translator` compute core (`src/llm.c`) is pure C23/POSIX and
runs on CPU everywhere.  When built with a GPU backend, the hot paths of
the forward pass (attention projections Q/K/V/O and the feed-forward
matvecs) are dispatched to the accelerator: NVIDIA via CUDA, AMD via
HIP/ROCm, Intel (and other vendors through OpenCL) via SYCL/oneAPI.

## Build

```
./configure --with-cuda      # NVIDIA: requires nvcc (CUDA toolkit)
./configure --with-hip       # AMD: requires hipcc (ROCm)
./configure --with-sycl      # Intel oneAPI: requires icpx (DPC++)
./configure --with-cuda --with-hip --with-sycl   # all backends in one binary
make -j
```

Without `--with-cuda`/`--with-hip`/`--with-sycl` the binary is 100 % CPU —
no GPU dependency at all (the GPU code in `src/llm-cuda.cu`,
`src/llm-hip.cpp` and `src/llm-sycl.sycl` is only compiled by the matching
toolchain).

## Usage

```
sigmoid-neuron-translator --backend cuda --gen ...   # NVIDIA
sigmoid-neuron-translator --backend hip  --gen ...   # AMD (ROCm)
sigmoid-neuron-translator --backend sycl --gen ...   # Intel oneAPI (SYCL)
# or via environment:
LLM_BACKEND=cuda|hip|sycl|cpu sigmoid-neuron-translator --gen ...
```

If the binary was built with CUDA but no GPU is present, the backend
request fails with `ENOTSUP` and the engine transparently falls back to
CPU.

## Design

- `include/llm-backend.h` — backend switch API (`llm_set_backend`,
  `llm_matvec`, `llm_attn_scores`, availability probes).
- `src/llm-backend.c` — portable dispatch; CPU reference math identical
  to the original `llm.c` helpers.
- `src/llm-cuda.cu` — nvcc-compiled kernels (NVIDIA):
  one thread per output element for `y = x @ W` (coalesced over the
  `dout` dimension), one thread per (t, s) pair for attention scores.
  Device workspace is allocated once and grown on demand; copies are
  synchronous for determinism.
- `src/llm-hip.cpp` — HIP/ROCm mirror of the same kernels for AMD
  GPUs (`hip*` runtime API, `hipLaunchKernelGGL`), compiled by hipcc
  (configure sets `CXX=hipcc`); the CUDA file can also be converted
  automatically with `hipify`. one thread per output
  element for `y = x @ W` (coalesced over the `dout` dimension), one
  thread per (t, s) pair for attention scores.  Device workspace is
  allocated once and grown on demand; copies are synchronous for
  determinism.
- `src/llm-sycl.sycl` — SYCL/oneAPI mirror of the same kernels
  (`sycl::queue`, USM `malloc_device`, `parallel_for`), compiled by
  `icpx -fsycl`.  One work-item per output element for `y = x @ W`,
  one per (t, s) pair for attention scores.  `gpu_selector_v` picks an
  Intel GPU (Level Zero) and falls back to any device; SYCL also
  targets other vendors through OpenCL, so the same source is the
  portable third backend.
- Training (`llm_train`) intentionally stays on CPU; only inference
  (`llm_forward`, `llm_forward_step`) is GPU-dispatched.

## Tests

`tests/test_backend.c` (run by `make check`) verifies the CPU path, the
clean refusal of CUDA/HIP/SYCL in CPU-only builds, and — on GPU hosts —
that each backend and CPU matvec results agree within float tolerance.
