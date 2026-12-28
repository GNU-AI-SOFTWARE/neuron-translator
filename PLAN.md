<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>
-->


# Sigmoid Neuron Translator — Project and roadmap

> Update 2026-11: the declared version remains **0.1.0**. The
> "v1.0 done" mentions below describe the old assessment, invalidated by
> the code review. The hardening fixes the model offsets, the buffers,
> the commands and the persistence ; the Linux tests and `distcheck`
> cover these paths. No QEMU/Hurd validation is performed in this
> pass. The server remains single-threaded, with snapshots per open and
> shared network state. The README and CHANGES.md describe the current
> contract.

`neuron-translator` is the **compute unit** of the GNU AI stack for
GNU/Hurd : a feedforward sigmoid neural network exposed as a Hurd
translator (`trivfs`), driven only by POSIX `read`/`write`.
It is designed for **very large networks** (100,000 neurons
and more) with a minimal memory footprint (`float32` storage,
contiguous allocation) and controlled CPU consumption (zero
allocation in the hot path). It does no orchestration, no
persistence, no transport : it turns a topology, weights and
an input vector into an output vector, and nothing else.

License: GPLv3 or later. Language: C23, POSIX.1-2008,
Hurd interfaces (`trivfs`).

---

## 1. Role and positioning

The Hurd spirit is respected : each responsibility stays in a
dedicated translator, the compute does only **compute**.

| Component | Responsibility | Link |
|---|---|---|
| `neuron-translator` | compute unit : feedforward sigmoid network, POSIX-driven | this repository |
| `orchestrator-translator` | coordination : scheduler, supervisor, evaluator, aggregator ; mounts N instances and aggregates their votes | gnu-ai/orchestrator-translator |
| `inference-translator` | dialogue interface : prompts, editor, structured queries, remote SSH mode | gnu-ai/inference-translator |
| `httpfs-translator` | pure HTTP → file system transport | gnu-ai/httpfs-translator |
| `data-base-translator` | PostgreSQL persistence (training data, executions, results) | gnu-ai/data-base-translator |
| `mistral-vm-debian-hurd` | headless QEMU CI sandbox : build and test on real GNU/Hurd | gnu-ai/mistral-vm-debian-hurd |

### What this translator guarantees to the others

- **A frozen command contract** : status, topology, inputs,
  `save`, `load`, `reset`. The orchestrator mounts as many instances
  as it wants via `settrans` and drives them without ever linking this
  binary or knowing its implementation.
- **Reproducibility** : a fresh mount carries deterministic
  pseudo-random weights (formula documented in the
  README) ; same topology and same weights always give the same
  output — the stack stays replayable.
- **Replaceability** : any compute backend that respects the same
  command contract can be mounted in place of this one. One
  day, a GPU backend would slot in as just another mounted component.

### What it does not do

- **No training** : nothing in this repository modifies a weight
  after initialization. Meaningful weights come from
  `.nn` files loaded via `load`, produced by an external
  trainer — the `.nn` format (v2) is the contract that this trainer
  implements. Training is a concern of the stack, separate from this
  translator.
- No orchestration, no network query, no persistence :
  no voting, no storage, no acquisition.

## 2. Main features

- **Memory efficiency** : `float32` storage (4 bytes instead of
  8), a single contiguous block for the whole network (arena allocator),
  compact structures, 16-byte alignment SIMD-compatible,
  linear growth with network size.
- **CPU efficiency** : sequential memory access (cache-friendly),
  minimal and predictable branches in the hot loops,
  critical functions inlined, zero allocation at run time
  after initialization.
- **Full POSIX driving** :
  - reading the network status and the current output with a
    simple `read` on the mount point ;
  - topology configuration (`echo '3,5,2' > /llm`, layers
    separated by commas or spaces) ;
  - providing inputs (the number of values must match
    exactly the size of the input layer) ;
  - `save <file>` / `load <file>` : network serialization
    (topology + weights) in the `.nn` format ;
  - `reset` : re-seeding of the volatile state (voltages, counters)
    without touching the weights.
- **Model** : sigmoid activation f(x) = 1 / (1 + exp(-x)), network
  feedforward input → hidden layers → output.

## 3. Architecture and data flow

The translator is mounted by `settrans` on a file system node (the
README examples use `/llm`). Everything goes through this
node : there is no dedicated client, no socket, no shared
library.

### Nominal flow of an inference

1. `settrans /llm …` : mount, `network_init()` allocates the single
   arena and seeds the weights (deterministic pseudo-random value
   in [-0.2, 0.2] — wiring placeholder, see *Scope* in the
   README).
2. `write` of a topology : reallocation of the arena to the new
   geometry.
3. `write` of the inputs : forward pass (`network_forward()`) without
   allocation ; the output becomes readable via `read`.
4. `load model.nn` (optional) : replaces the weights with those of a
   trained network — without this loading, the outputs are
   reproducible noise : the plumbing works, the numbers
   mean nothing.
5. `save result.nn` : broadcast of the current network to another
   mount, possibly on another machine of the stack.

In the full stack, the orchestrator repeats this pattern on
`/llm1..N` and aggregates the votes ; data-base-translator archives what
was computed, replayable identically later.

## 4. Design decisions

### An inference engine, not a trainer

A fresh mount votes on noise as long as no `.nn` file
is loaded — and that is accepted : what is proven is the
plumbing (fault isolation, auditability, composability,
replayability of the same numbers). Training lives elsewhere in the
stack ; this repository only specifies the format contract through which
trained weights enter.

### `float32` and contiguous arena

A single memory block for the whole network, 16-byte aligned :
cache locality, possible SIMD, zero fragmentation, linear
growth. The forward pass allocates nothing : what is measured at
mount time is what is consumed at run time.

### `.nn` v2 format : frozen contract

`NET_FILE_VERSION` is 2 ; the serialized topology changed with
the removal of the spiking parameters and v1 files are
rejected by `network_load()`. The format is documented field by
field in the README : it is the only entry point for an external
trainer, it will not change silently.

### Spiking parameters removed

The `threshold`, `leak_rate` and `refractory_length` fields were
set and displayed but never read : `network_forward()` has
always been a pure sigmoid feedforward. They were removed from
`NetworkTopology`, from `network_init()` and from the status
view (see `CHANGES.md`, 2026-10) : no dead code, no README
promise left unkept.

### Multitasking and multi-user

The translator serves several callers and several users
simultaneously : writes properly serialized, read state
private to each reader, no unprotected global state.

## 5. Phases

### Phase 0 — Specification and contracts (done)

Frozen scope : POSIX commands, `.nn` format,
zero-allocation guarantee. The README is authoritative.

### Phase 1 — MVP : translator + forward pass (done)

`trivfs` mounted by `settrans`, `float32` arena, optimized forward pass,
readable status, inputs/outputs via `write`/`read`.

### Phase 2 — Commands and serialization (done)

`save`/`load`/`reset`, `.nn` v2 format, explicit rejection of
v1 files, persistence tests (truncated file, corrupted
magic, trailing bytes).

### Phase 5 — Sparse models with 10^12 parameters, `.nn` v3 format (delivered)

32-bit layer sizes, logical weight matrix : only the
`nnz` non-zero entries are materialized. `topology-sparse
1000,1000000,1000000` declares 1,001,000,000,000 parameters (~10^12)
for ~19 Mo of RAM. `save`/`load` v3, `load` v2 still accepted,
v1 rejected. Tests : init/forward/save/load v3 + ceiling refusals
(`make check` 3/3 host and Hurd VM).

### Phase 3 — Hardening, tests, v1.0 (done)

Minimal homemade harness (`CHECK` macros, counters, zero external
framework, `make check`), C23/POSIX.1-2008 portability verified, build and
end-to-end tests in the QEMU sandbox of
[mistral-vm-debian-hurd](https://github.com/gnu-ai/mistral-vm-debian-hurd).

### Phase 4 — The neuron as an LLM : grounded textual answers (in progress)

- Text input : the same `inf_text_to_vector` vectorization as
  `inference-translator` is writable into `/llm<N>/input` ; the
  `Output:` section read back is the LLM's answer, decodable by
  `inf_vector_to_text`.
- Learned model : `.nn` v2 trained from `/db/training_data`
  (`scripts/train-from-db.py` of `inference-translator`, backprop on
  question→answer pairs), loaded via
  `echo 'load model.nn' | tee /llm1` ; each model version is
  versioned on the orchestrator side (table `models`).
- **Deliverable** : neuron answering in text to a prompt, versioned `.nn`
  model.
- **Acceptance** : in the Hurd VM, `/reply <question>` from the
  `inference` client receives the neuron's output, grounded on `/db`
  (`sources` citing `source_url` + checksum).
- **Depends on** : v1.0 (done) + data-base phase 3 (`training_data`
  served) + inference phases 9–10.

Current state (October 2026) : **v1.0, done** — `src` + `tests`.
This repository has no open work item anymore : it serves as a stable
compute contract for the rest of the stack ; what comes next (bigger
models, GPU) happens on the system side (see the `WIP.md` of
[gnu-ai/hurd](https://github.com/gnu-ai/hurd)).

## 6. Synthetic milestones

| Phase | Content | Depends on | State |
|---|---|---|---|
| 0 | Specification, contracts, `.nn` format | — | done |
| 1 | MVP : translator, arena, forward pass | 0 | done |
| 2 | `save`/`load`/`reset`, v2 format, persistence tests | 1 | done |
| 3 | Hardening, test harness, v1.0, Hurd CI | 1, 2 | done |
| 4 | Grounded textual answers, `.nn` learned from `/db` | 3 + data-base 3 | in progress |
| 5 | Sparse models with 10^12 parameters, `.nn` v3 | 3 | delivered |

This translator is the lowest brick of the stack : everything
above it (orchestrator, aggregation, votes) assumes this
contract holds. It will evolve through explicit format versions
(`NET_FILE_VERSION`), never through silent change.

Claire Marie Coralie Énée — claire@gnu-ai.org
GNU AI — https://gnu-ai.org
