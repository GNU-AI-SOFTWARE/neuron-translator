<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

This file is part of the Neuron Translator and is free software:
you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.
-->

# CHANGELOG — Neuron Translator

Format "Keep a Changelog", semantic versioning. The `.nn` format is a
frozen contract: any evolution goes through a format version bump
(v2 → v3 → v4 → v5), never silently.

## [0.2.2] — 2026-12-21

## [0.2.0] — 2026-12-08

### Fixed
- `slice A:B` can no longer overflow the I/O buffers (sized to the largest layer); validation of the requested range
- `.nn` v4 files: `total_rec_weights` must equal `dst*src` (OOB read otherwise)
- `llm_forward`/`llm_train`/`llm_loss` reject ids >= LLM_VOCAB and cap n at LLM_TRAIN_SEQ ; SHA-256 seal comparison in constant time
- cap on the `rec_weights` allocation ; weights freed on model replacement

## [0.1.2] — 2026-11-30

## [Unreleased]

### Added — phase 1.5 (Vsora roadmap): transformer pipeline sharding

- `llm_slice(lo,hi)` + `llm_forward_step_x(xin, id, pos)` : incremental
  forward restricted to a block range, the hidden vector (D=32)
  passed between shards ; `llm_hidden_row`, `llm_sample_row0`
- node commands: `llm slice A:B`, `llm kvreset`, `llm step <pos> token|vec`,
  `llm sample`, `llm tok2text` ; status publishes `LLM hidden (last):` (%.9g,
  exact float32 round-trip) and `LLM next:`
- test_llm.c : split pipeline == full forward (max diff 0)

### Added — phase 1.4 (Vsora roadmap): sealed and transactional `.llm` v3

- **Internal SHA-256** (`src/sha256.c`, FIPS 180-4, tested on the "abc" vector)
- **`.llm` v3** : header + payload (params + BPE table) + `traininfo`
  trailer (lr, epochs, loss, timestamp) + SHA-256 digest of everything ;
  `llm_save` writes v3, `llm_load` accepts v1/v2/v3
- **Transactional loading** : the file is read and verified in full
  BEFORE touching the model — on error (checksum EINVAL,
  truncation EIO, > 64 Mio EFBIG) the model is left unchanged
- `llm_train` records the traininfo ; test_llm.c : +9 tests
  (SHA vector, v3 round-trip, corruption, truncation, v1/v2 legacy)
- **`.llm` fuzzing** : `tests/fuzz_llm.c` + v1/v2/v3 seeds in `fuzz.sh`
  (×300 mutations/driver) — 0 crash, clean rejections, transactional
  contract verified by the driver

### Added — phase 1.1 (Vsora roadmap): modern LLM core

- **BPE** : `llm_bpe_train` (deterministic greedy merges), `llm_bpe_install`,
  `llm_encode`/`llm_decode`, 8k vocab (ids 0..255 bytes, 256..258 control,
  259+ merges) ; node command `bpe <corpus> <n_merges>`
- **KV-cache + streaming decode** : `llm_forward_step` (incremental
  forward O(pos), identical to the full forward — test at 1e-5, measured diff 0),
  **4k** context (`LLM_MAX_SEQ` 64 → 4096), training window
  `LLM_TRAIN_SEQ` 256 to bound the scratch
- **top-k / top-p** : `llm_generate_ex` (temperature + top-k + nucleus),
  node command `genx <temp> <topk> <topp> <max> <seed> <prompt...>`
- **`.llm` v2** : persisted BPE table (v1 backward-compatible in read)
- `test_llm.c` : +8 tests (BPE round-trip, KV==full, top-k==argmax,
  4k context, v2 round-trip) — 6/6 `make check` host and Hurd VM


### Added (post-0.1.2)

- **`.nn` v5 format (C2)** : v4 payload + `TRN5` 48-byte trailer
  (lr, epochs, final loss, timestamp) ; command `traininfo
  <lr> <epochs> <loss>` ; `Trained (v5):` line in the node status ;
  v2/v3/v4 remain loadable, v1 and bad trailer rejected
- fuzz : v5 seed + hostile command seeds (5 drivers, 0 crash)
- fix : `fuzz_nn`/`fuzz_cmd` removed from TESTS (drivers fuzz.sh)
