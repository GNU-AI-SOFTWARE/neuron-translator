<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>
-->


# Sigmoid Neuron Translator for GNU Hurd

A sigmoid feedforward network exposed as a GNU Hurd translator. The current
implementation supports 2–8 layers, up to 8,192 neurons per layer and 256M
weights. Version 0.1.0 is undergoing correctness hardening; it is not a
validated production release. Linux tests exercise the compute and command
cores; they do not validate Mach RPC integration.

## Features

### Memory Efficiency
- **float32 storage**: Parameters and activations use float32; dot products accumulate in double to avoid intermediate overflow
- **Contiguous allocation**: Single memory block for entire network (arena allocator)
- **Compact structures**: Minimum padding, optimal data packing
- **16-byte arena alignment**: Individual subarrays are not guaranteed SIMD alignment
- **Memory growth**: Proportional to neurons plus weights; dense weights scale as the product of adjacent layer widths

### CPU Efficiency  
- **Cache-friendly**: Sequential memory access patterns
- **Minimal branching**: Predictable execution in hot loops
- **Inline functions**: No call overhead for critical functions
- **Allocation-free forward pass**: Commands, snapshots and persistence may allocate
- **Optimized forward pass**: Hand-tuned for performance

### Neuron Model
- **Sigmoid activation**: f(x) = 1 / (1 + exp(-x))
- **Feedforward network**: Input -> Hidden Layer(s) -> Output
- **Contiguous memory layout**: All data in single block
- **Low overhead**: Designed for thousands of neurons

### Training metadata (format v5, phase C2)

A v5 file is a v4 payload plus a fixed 48-byte `TRN5` trailer
(learning rate, epochs, final loss, unix timestamp).  The weight
layout is unchanged; v2/v3/v4 files remain loadable and v1 is
rejected.  Set the metadata with `traininfo 0.05 200 0.001234`, then
`save model.nn` writes v5 and `load model.nn` restores it (the node
state shows `Trained (v5): ...`).  The external trainer
(`inference-translator/scripts/train-from-db.py`) emits v5 directly
and can archive the model into the `/db` `models` table with
`--archive`.

### Biological correspondences (format v4, brain-inspired dynamics)

| Biology | Implementation | Command |
|---|---|---|
| neuron (soma) | sigmoid unit with hidden state | — |
| synapse | float32 weight (dense, or sparse entry in v3) | — |
| membrane time constant | leaky integration `state = (1-dt/tau)*state + Σw·x` | `tau 20.0`, `dt 1.0` |
| resting potential | `reset_potential` (voltage reset) | `reset` |
| cortical top-down loops | recurrent weights, one step delayed (`prev_state`) | `topology 10,20,5 rec 20:10` |
| neuromodulation (dopamine/attention) | per-layer gain on the sigmoid slope | `mod 1.0,1.2,0.8` |
| fatigue / habituation | per-neuron energy budget, local gain fade | `energy 100` |
| firing rate coding | output = `f_max · sigmoid(state)` | `mode rate`, `fmax 100` |
| cortical columns (population vote) | N mounted instances, weighted mean | `scripts/vote.sh "…" N "w…"` |
| plasticity (learning) | **external trainer only**, emits `.nn` files | `save`/`load` |

Each `input` is timestamped (`last_input`, CLOCK_MONOTONIC, shown in
status). **Limits of the analogy**: this is a rate-model toy — real
neurons have ~10 000 synapses each with per-synapse chemistry, spiking
dynamics, glia, etc.; scale here is thousands of units, not 10^11.

## Specification Compliance

This implementation complies with:
- **C23 Standard**: Full C23 compliance
- **POSIX Standard**: POSIX.1-2008 compliant
- **GNU Hurd Documentation**: Follows Hurd translator guidelines
- **GNU AI Requirements**: https://gnu-ai.org/doku.php?id=start

## Installation on GNU/Hurd

### Prerequisites
- GNU/Hurd system (Debian GNU/Hurd recommended)
- GCC 13+ with C23 support (`-std=c23` or `-std=c2x`)
- Hurd development libraries
- Mach IPC headers

### Quick Setup

```bash
# Clone repository
git clone git@github.com:gnu-ai/neuron-translator.git
cd neuron-translator

# Build with the autotools chain shared by the whole GNU AI stack
./autogen.sh
./configure
make
make check          # CLI conformance test (--version / --help)

# Install
sudo make install

# Create mount point
sudo mkdir -p /llm

# Set translator
sudo settrans -cg /llm /hurd/sigmoid-neuron-translator

# Optional: allow writes without sudo (the node is owned by root)
sudo chmod 666 /llm
```

The translator also answers the GNU base commands like any other
GNU tool:

```bash
sigmoid-neuron-translator --version
sigmoid-neuron-translator --help
```

### Writing commands to the translator

The `/llm` node is owned by root, so plain redirection as a normal user
fails with `Permission denied` (and `sudo echo ... > /llm` does not help:
bash opens the redirection as your own user before sudo runs). Write
commands through a pipe to `tee`:

```bash
echo '3,5,2' | sudo tee /llm
```

Or run `sudo chmod 666 /llm` once, then plain redirection works:

```bash
echo '3,5,2' > /llm
```

## Scope: an inference engine, not a trainer

This translator is the **compute unit** of the GNU AI stack: it turns a
topology, a set of weights and an input vector into an output vector,
by plain POSIX reads and writes. It contains **no training step** —
nothing in this repository ever changes a weight after
initialization. What the weights *are* therefore matters as much as
what the code does with them:

- **A fresh mount carries untrained weights.** `network_init()` seeds
  every weight deterministically from its index
  (`((i * 2654435761) & 0x7FFFFF) / 0x7FFFFF * 0.4 - 0.2`, i.e. a
  fixed pseudo-random value in [-0.2, 0.2]). This is a **wiring
  placeholder**, reproducible across mounts, so that the stack can be
  exercised end to end (topology in, output out) — but the outputs are
  noise. N instances mounted by the orchestrator each vote on their
  own noise until real weights are loaded.
- **Meaningful weights come from a `.nn` file**, loaded with the
  `load <file>` command. A `.nn` file is produced either by the
  `save <file>` command of another instance, or by an **external
  trainer** that emits the documented format (see *The .nn model
  format* below). A reference trainer is provided as
  [`scripts/train_nn.py`](scripts/train_nn.py) (with
  [`scripts/jsonl_to_nn_data.py`](scripts/jsonl_to_nn_data.py) to
  vectorize text JSONL first) — it trains a small
  dense sigmoid MLP on JSONL `{"input":…, "output":…}` vectors and
  writes the `.nn` v2 layout directly (see *Producing a .nn file*
  below). Training remains a separate concern of the stack: the
  orchestrator archives training data through data-base-translator.

If the stack is mounted and driven without loading weights, the
compute claim is limited to "the plumbing works": every translator
keeps its structural guarantees (fault isolation, auditability,
composition, replayability of the *same* numbers), and the numbers
themselves remain pseudo-random until a trained file is loaded.

## Usage

### Reading Translator Status

```bash
# View network information and current output
cat /llm
```

Output includes:
- Network topology (layer sizes)
- Initial voltage parameter (reset potential)
- Memory usage
- Statistics (forward passes, neuron activations)
- Current output values

### Configuring the Network

Prefer explicit commands: `topology 10,20,5` and `input 1,2,...`.
Legacy numeric commands remain topology-first for compatibility: a vector
of positive integers can otherwise be mistaken for a topology.

Each write must contain exactly one complete command (up to 1 MiB).
Oversized writes, embedded NULs, multiple lines, extra values and non-finite
inputs are rejected. Clients sending large vectors must issue one write and
check its result; a stream split across writes is not a command-framing protocol.

```bash
# Set topology (comma or space separated)
echo 'topology 10,20,5' | sudo tee /llm

# Or with spaces
echo 'topology 10 20 5' | sudo tee /llm
```

This creates a network with:
- Input layer: 10 neurons
- Hidden layer: 20 neurons  
- Output layer: 5 neurons

### Providing Input

```bash
# Set input values (comma or space separated)
# The number of values must exactly match the input layer size
echo 'input 0.5,0.3,0.8,0.1,0.9,0.2,0.4,0.6,0.0,0.7' | sudo tee /llm
```

The input must match the number of neurons in the input layer. When input is provided, the forward pass is automatically executed, and the output is available for reading.

### Saving and Loading Weights

```bash
# Write the current network (topology + weights) to a .nn file
echo 'save /tmp/model.nn' | sudo tee /llm

# Load a trained (or saved) network from a .nn file
echo 'load /tmp/model.nn' | sudo tee /llm

# Re-seed the scratch state (voltages, counters) without touching
# the weights
echo 'reset' | sudo tee /llm
```

`load` is the only way a weight ever changes after `network_init()`.
A failed or inconsistent load leaves the previously mounted network
untouched (the load is transactional: everything is validated into
local state before being committed).

Topology changes are transactional as well. Reset clears inputs, outputs and
counters, retaining weights and biases; hidden scratch voltages use the reset
potential. Loading restores input/output buffers from the saved voltage arrays.
Save writes a private (0600) temporary regular file, checks flush/close errors,
then atomically replaces the target. Devices and symlink save targets are
rejected. Load accepts regular files only. On Hurd, `save` and `load` require
the translator owner's UID or root, because paths resolve with the server's
credentials. Other writers can operate the shared network but cannot use its
filesystem privileges.

### Generative LLM (mini transformer)

Alongside the sigmoid network, the node embeds a small but real
autoregressive language model (`src/llm.c`): byte-level tokenizer,
token + position embeddings, causal multi-head self-attention blocks
with RMSNorm, a vocabulary head, and SGD training by full manual
backpropagation. Four commands drive it on the `/llm` node:

```bash
# SGD training on a text corpus (loss printed on the console log)
echo 'train /root/corpus.txt' | sudo tee /llm

# Autoregressive generation from a prompt (shown by `cat /llm`)
echo 'gen bonjour le monde' | sudo tee /llm

# Persist / reload the generative model (.llm format, magic 'LLM1')
echo 'llm save /tmp/model.llm' | sudo tee /llm
echo 'llm load /tmp/model.llm' | sudo tee /llm
```

The same model is drivable from any host through the verification
binary:

```bash
sigmoid-neuron-translator --gen "bonjour" --train corpus.txt \
    --steps 800 --tokens 24 --temp 0     # temp 0 = argmax
```

### The .nn Model Format (v4 — brain-inspired dynamics; backward-compatible with v2)

The format is the contract between this translator and any external
trainer: anything that writes this layout produces a loadable
network. The file is the in-memory layout of the running program
written out field by field, so on a given platform it is fixed and
exact; the canonical platform is 64-bit little-endian Hurd (x86_64).

The default save format is v4 (BIO), which appends a brain-inspired
dynamic state block (leaky state, energy, time constants, timestamp,
modulation gains, rate mode and recurrent weights) after the v2
payload. v2 readers stop at the biases, v4 readers get the full block.
v2/v3/v4 files remain loadable; v1 files are rejected.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `0x4E455552` (bytes `52 55 45 4e` on little-endian) |
| 4 | 2 | format version, `2` (uint16; version 1 files are rejected) |
| 6 | 1 | `layer_count` (2..8) |
| 7 | 1 | (alignment padding) |
| 8 | 16 | `layer_sizes[8]` (uint16 each, first `layer_count` used, none 0 or > 8192) |
| 24 | 2 | `input_size` (must equal `layer_sizes[0]`) |
| 26 | 2 | `output_size` (must equal `layer_sizes[layer_count-1]`) |
| 28 | 2 | (alignment padding) |
| 30 | 4 | `reset_potential` (float32; initial scratch voltage) |
| 34 | 4 | (struct padding, 3 bytes + alignment) |
| 38 | 8 | `total_neurons` (size_t; must match the recomputed value) |
| 46 | 8 | `total_weights` (size_t; recomputed and checked) |
| 54 | 8 | `total_biases` (size_t; recomputed and checked) |
| 62 | 8*layer_count | `layer_offsets` (size_t each) |
| .. | 8*(layer_count-1) | `weight_offsets` (size_t each) |
| .. | 8*layer_count | `bias_offsets` (size_t each) |
| .. | 4*total_neurons | `voltages` (float32 each; scratch state) |
| .. | 4*total_weights | `weights` (float32 each) |
| .. | 4*total_biases | `biases` (float32 each) |

(The `NetworkTopology` struct occupies bytes 6..37 — its measured
layout on 64-bit little-endian is `sizeof == 32` with `layer_count`
at 0, `layer_sizes` at 2, `input_size` at 18, `output_size` at 20,
`reset_potential` at 24.)

### The .nn Model Format (v3 — sparse trillion-parameter models, phase 4)

Version 3 keeps the same magic but declares sparse models: layer
sizes are 32-bit and the weight matrix is *logical* — only the
non-zero entries are stored. A topology such as
`1000,1000000,1000000` declares 1 001 000 000 000 (~10^12, "1000
billion") parameters while materializing only `nnz` weights, so a
trillion-parameter model fits in megabytes of RAM. Version 2 files
remain loadable; version 1 files are still rejected.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `0x4E455552` |
| 4 | 2 | format version, `3` (uint16) |
| 6 | 52 | `NetworkTopologyV3`: `layer_count` (u8), padding (3), `layer_sizes[8]` (uint32 each, ≤ 1 000 000), `input_size` (u32), `output_size` (u32), `reset_potential` (float32), reserved (4) |
| 58 | 8 | `total_neurons` (size_t; recomputed and checked) |
| 66 | 8 | `total_weights` (size_t; logical count, may reach 2^44) |
| 74 | 8 | `total_biases` (size_t) |
| 82 | 8 | `nnz` (size_t; materialized non-zero weights, ≤ 16M) |
| .. | 8*layer_count | `layer_offsets` (size_t each) |
| .. | 8*(layer_count-1) | `weight_offsets` (size_t each) |
| .. | 8*layer_count | `bias_offsets` (size_t each) |
| .. | 12*nnz | `sparse_weights` (`uint64` logical index + `float32` value, sorted by index, in range) |
| .. | 4*total_neurons | `voltages` (float32 each) |
| .. | 4*total_biases | `biases` (float32 each) |

Declare one with the `topology-sparse 1000,1000000,1000000 [nnz]`
command (plain `topology` auto-selects the sparse initializer when a
layer exceeds 65535 or the dense weight cap is exceeded).

Key rules, enforced by `network_load()`:

- the totals, offsets and sizes in the file are **never trusted**:
  they are recomputed from `layer_sizes` and must match exactly;
- upper limits bound the damage a hostile file can request
  (16M neurons, 256M weights);
- the weight matrix of layer `i` (1-based, hidden/output layers) is
  a row-major `layer_sizes[i] * layer_sizes[i-1]` block, immediately
  followed by the next layer's block; the bias vector of layer `i`
  has `layer_sizes[i]` entries.

### Producing a .nn file

`scripts/train_nn.py` (pure Python standard library, no dependencies)
trains a small dense sigmoid network on vector data and writes a
loadable `.nn` v2 file:

```bash
# data.jsonl: one {"input": [..], "output": [..]} per line
python3 scripts/train_nn.py --data data.jsonl --topology 2,8,1 \
    --epochs 500 --lr 0.5 --out model.nn

# text data first? convert it to vector JSONL with the companion tool:
#   input:  {"conversations": [{"from": "human", ...}, {"from": "gpt", ...}]}
#           or {"question": ..., "answer": ...} or {"text": ...} per line
#   output: {"input": [..], "output": [..]} per line
python3 scripts/jsonl_to_nn_data.py --in conversations.jsonl \
    --out data.jsonl --dim 16 --out-dim 4
python3 scripts/train_nn.py --data data.jsonl --topology 16,32,4 \
    --epochs 200 --out model.nn

# in the VM (or on any host), load it into the translator:
echo 'topology 2,8,1' > /llm1
echo 'load /path/to/model.nn' > /llm1
echo 'input 0.9,0.9' > /llm1
cat /llm1
```

Without `--topology`, input/output sizes are taken from the first
record and a single hidden layer is used. The script self-checks by
parsing the written file back and running one sample through it.
Note the format is a dense feedforward MLP: a transformer LLM does not
fit it — use the trainer for small vector models; large models are
served through the stack's retrieval path (`/db` + `/reply` in
inference-translator).

### Example Session

```bash
# Configure network
echo '3,5,2' | sudo tee /llm

# View configuration
cat /llm
# Output shows: 3 layers, sizes 3-5-2, etc.

# Set input (3 values for a 3-neuron input layer)
echo '0.5,0.3,0.8' | sudo tee /llm

# View output (automatically updated)
cat /llm
# Output shows new output values

# Change topology
echo '5,10,3' | sudo tee /llm

# Set new input (now 5 values)
echo '0.1,0.2,0.3,0.4,0.5' | sudo tee /llm

# View results
cat /llm
```

## Implementation Details

### Memory Layout

All network data is stored in a single contiguous memory block with the following layout:

```
[voltages][weights][biases][input_buffer][output_buffer]
```

This provides:
- **Single allocation**: Only one malloc call
- **Better cache locality**: All data is close together
- **Easier management**: Simpler to allocate and free
- **Memory-mapped file support**: Could be extended to use mmap()

### Forward Pass Algorithm

The forward pass uses the following optimized algorithm:

```c
for each layer (starting from first hidden layer):
    for each neuron in layer:
        sum = bias + Σ(input_neuron × weight)
        output = sigmoid(sum)
```

Key optimizations:
- Pre-calculated memory offsets
- Sequential memory access
- Inline sigmoid function
- No dynamic allocation

### Neuron Parameters

The model has a single parameter:

- **Reset Potential**: -80.0 mV — the value that fills the scratch
  voltage array at init and reset time.

Earlier revisions documented a spiking model (threshold -55 mV, leak
0.1, refractory 5).  Those parameters were never read by the forward
pass, which is and always was a plain sigmoid feedforward; they were
removed in `.nn` format version 2 (see *The .nn Model Format*).

## Memory Usage Examples

| Network Topology | Neurons | Weights | Memory Usage |
|------------------|---------|--------|--------------|
| 10-20-5 | 35 | 300 | 1,500 bytes |
| 784-256-128-10 | 1,178 | 234,752 | ~926 KiB |
| 1000-500-100 | 1,600 | 550,000 | ~2.11 MiB |
| 8192-1000-100 | 9,292 | 8,292,000 | ~31.7 MiB |

## Files

- `src/main-hurd.c` — entry point on GNU/Hurd (trivfs startup, argp)
- `src/main.c` — verification entry point for non-Hurd POSIX systems
- `src/neuron.c` — the compute core: init, forward pass, save/load
- `src/commands.c` — portable command parsing and bounded status formatting
- `src/trivfs-hooks.c` — the trivfs server (reads, writes, status)
- `include/neuron.h` — the data structures and the `.nn` format constants
- `configure.ac`, `Makefile.am`, `src/Makefile.am`, `tests/Makefile.am` — the autotools build
- `README.md` — this documentation
- `LICENSE` — GNU GPLv3 license

## Compilation

The code uses:
- **C23 standard** (detected by configure: `-std=c23` or `-std=c2x`)
- **POSIX compliance** for portability
- **Hurd trivfs** for the translator interface
- **GNU Mach IPC** for inter-process communication

### Build Commands

```bash
./autogen.sh   # autoreconf, run once after cloning
./configure    # picks the right main for the host (Hurd or not)
make           # builds sigmoid-neuron-translator
make check     # CLI, model and regression suites
make distcheck # build and test the distributable source archive
make install   # /hurd on Hurd; prefix/bin on other hosts
```

On GNU/Hurd the binary is the real translator (main-hurd.c linked
against `-ltrivfs -lfshelp -lports -lshouldbeinlibc`); on any other
POSIX system the same name builds the verification binary driven by
main.c, so the code compiles and the tests run everywhere.

## Development

### Running GNU/Hurd VM

For testing and development:

```bash
# Download pre-built Hurd image (32-bit)
wget https://cdimage.debian.org/cdimage/ports/stable/hurd-i386/debian-hurd.img.tar.gz
tar xzf debian-hurd.img.tar.gz

# Start VM (requires KVM)
kvm -m 2G -drive file=$(echo debian-hurd*.img),cache=writeback

# 64-bit pre-release (experimental)
wget https://cdimage.debian.org/cdimage/ports/latest/hurd-amd64/debian-hurd.img.tar.gz
tar xzf debian-hurd.img.tar.gz
kvm -m 2G -drive file=$(echo debian-hurd*.img),cache=writeback
```

Inside Hurd VM:
```bash
# Set up network (required for apt)
echo "nameserver 8.8.8.8" > /etc/resolv.conf

# Install build tools
apt update
apt install build-essential gcc hurd-dev git make

# Clone and build
cd /tmp
git clone https://github.com/gnu-ai/neuron-translator.git
cd neuron-translator
make
sudo make install
```

### Cross-Compilation (Advanced)

The build system is autotools, so cross-building from Linux is a
cross toolchain plus the usual triple:

```bash
./autogen.sh
./configure --host=x86_64-gnu   # with the matching cross toolchain
make
```

Cross-compiling to GNU/Hurd also requires MIG and the Hurd/glibc
headers for the target; building natively on a Hurd system (as in
the VM instructions above) is the supported path.

## Code Style

This implementation follows the **Claude Delannoy** style:
- **Extensive comments**: Every function and major code block is documented
- **Educational**: Explains the "why" not just the "what"
- **Clear structure**: Well-organized with logical sections
- **Consistent formatting**: Proper indentation and spacing
- **Descriptive names**: Self-documenting variable and function names

## Compliance with GNU Hurd Documentation

This translator implements the following from the [GNU Hurd documentation](https://www.gnu.org/software/hurd/hurd/documentation.html):

1. **Trivial Filesystem (trivfs)**: Uses the standard trivfs interface
2. **Mach IPC**: Proper message passing with Mach ports
3. **Translator Protocol**: Follows the Hurd translator conventions
4. **Error Handling**: Returns proper error_t codes
5. **Port Management**: Correctly manages Mach ports

## Compliance with GNU AI Requirements

This implementation satisfies the requirements from [https://gnu-ai.org/doku.php?id=start](https://gnu-ai.org/doku.php?id=start):

- **Memory efficiency**: Single contiguous allocation, float32 storage
- **CPU efficiency**: Optimized forward pass, cache-friendly access
- **Scalability**: Supports thousands of neurons
- **Multiple callers**: a single-threaded RPC loop serializes commands on one
  shared network. Each open reader retains a snapshot across partial reads;
  seek to zero or reopen to refresh it. A successful write refreshes that
  handle's snapshot. Separate writers are not isolated inference sessions;
  clients must coordinate write/read pairs or use separate translator instances.
- **POSIX compliance**: Follows POSIX standards
- **C standard compliance**: Uses C23 standard
- **Extensive documentation**: Claude Delannoy style comments
- **Hurd integration**: Full trivfs translator implementation

## Cluster Operation

As of orchestrator phase 3, GNU AI runs on multi-node Hurd clusters:
instances of this translator are launched on remote nodes and driven
by the orchestrator over SSH. This translator is deliberately
unchanged by that — each node runs its own instance, driven by local
POSIX `write`/`read`, and the contract (write topology, write input,
read status/output) is identical whether the instance is local or
remote. No network capability is added to this translator:
distribution is the orchestrator's responsibility.

## Troubleshooting

### Compilation Errors

If you encounter compilation errors:

1. **Missing headers**: Ensure you have Hurd development packages installed:
   ```bash
   apt install hurd-dev libhurdfs-dev
   ```

2. **Type errors**: Check that all types match the Hurd headers. The code uses compatible POSIX types.

3. **Linker errors**: Ensure all required libraries are linked. The Makefile includes all necessary libraries.

### Runtime Issues

1. **settrans fails**: Make sure the translator binary is in `/hurd/` or specify the full path.

2. **Permission denied on writes**: The node enforces the underlying file's permissions. Write via `echo '...' | sudo tee /llm`, or run `sudo chmod 666 /llm` once. Note that `sudo echo ... > /llm` does not work: bash performs the redirection as your own user before sudo runs.

3. **Translator not responding**: Check that the translator is running with `ps aux | grep sigmoid-neuron-translator`.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a pull request

## License

GNU General Public License version 3 or later. See [LICENSE](LICENSE) for details.

```
Copyright (C) 2026 GNU AI Project
Author: Claire <claire@gnu-ai.org>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
```

## Repository layout

```
├── src/        translator / module source (C)
├── tests/      test suite + security tests (run: make check)
├── docs/       guides and specs
├── scripts/    helper scripts (install, deploy, ingest, VM)
├── models/     trained model snapshots (where present)
├── autogen.sh / configure.ac / Makefile.am   autotools build
└── README.md SPEC.md PLAN.md CHANGELOG.md    project docs
```
