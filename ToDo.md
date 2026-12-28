<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>
-->



# GNU AI — Consolidated ToDo (full stack)

## 1. Repository status (October 2026)

| Repository | Status | Current phase |
|---|---|---|
| `neuron-translator` | 0.1.0 : hardening in progress (2026-11 review) | Fixes and tests on Linux ; Hurd integration not revalidated |
| `mistral-vm-debian-hurd` | Done (QEMU CI sandbox) | — |
| `httpfs-translator` | In progress: phases 2–3 done (transport + htmlfs/jsonfs/csvfs) | 1 (CI) + end of 3 (cluster) + 4 |
| `data-base-translator` | No code (PLAN.md only) | **0 to code first** |
| `orchestrator-translator` | No code (PLAN.md only) | **0, right after data-base** |
| `inference-translator` | No code (PLAN.md only) | 0–1, parallel track |

## 2. Priority order — translators to code first

Rationale from the dependencies in the PLAN.md files:

1. **`data-base-translator` phases 0–1** — the orchestrator integrates PostgreSQL
   *from its phase 1* and writes directly against the frozen contract: nothing
   can move forward without the minimal scope (schema creation + writing of
   `runs` and `run_instances`).
2. **`orchestrator-translator` phases 0–1** — core of the stack ; its phase 0
   (contracts + SQL schema) is co-frozen with data-base phase 0 (cross-review).
3. **`inference-translator` phases 0–1** — direct prerequisite of the
   orchestrator's phase 3 (network acquisition) ; can proceed in parallel with
   the orchestrator's phase 1.
4. **`httpfs-translator`** (end of phase 1 CI + phase 3 cluster item) —
   the essentials are already delivered ; finishing touches to interleave.
5. The rest follows the phase order below.

## 3. P0 — Critical (blocks the whole stack)

### data-base-translator
- [ ] Phase 0 : take over the `orchestrator → database` contract + SSH key
      registry (`inference → database`) ; freeze of the `/db` tree ;
      `schema.sql` (source of truth, section 6 of the PLAN) ; mounting
      conventions (`conninfo`, options `create`/`verify`/`readonly`).
- [ ] Phase 0 : deliverable `SPEC.md` + compilable skeleton ; **cross-review**
      with orchestrator-translator and inference-translator.

### orchestrator-translator
- [ ] Phase 0 : freeze the contracts (section 3.3), JSON task descriptor
      format, `storage_write`/`storage_read` layer (data-base-translator
      backend by default, memory for tests only),
      mount points `/llm<N>`, `/web`, `/inference`, `/db`,
      `/orchestrate`, JSON trio `request`/`status`/`result`.
- [ ] Phase 0 : deliverable `SPEC.md` + compilable skeleton.

## 4. P1 — Stack MVP (data-base + orchestrator, synchronized)

### data-base-translator
- [ ] Phase 1 : libpq connection to the mount, idempotent schema creation,
      readable `/db/status`.
- [ ] Phase 1 : prepared writes of `runs`, `run_instances`,
      `training_data` with returned identifier ; duplicate `checksum` reported
      as status `duplicate`.
- [ ] Phase 1 : compilable under Hurd, `make check` green.
- [ ] Acceptance : the orchestrator's phase 1 persists its
      `runs`/`run_instances` via `/db`, rows visible from SQL.

### orchestrator-translator
- [ ] Phase 1 : scheduler (N `neuron-translator` instances on `/llm1…N`,
      different topologies), input distribution, output collection.
- [ ] Phase 1 : aggregator (majority vote + uniform average) ;
      minimal `/orchestrate` translator : `run`, `status`, `result` (trio
      JSON types 2–3).
- [ ] Phase 1 : persistence from the first execution via `/db`.
- [ ] Acceptance : full execution under Debian GNU/Hurd (QEMU), 2 then 8
      instances, `make check` green, trace in `runs`/`run_instances`.

### httpfs-translator (to interleave, no dependency)
- [ ] Phase 1 : Debian GNU/Hurd GitHub Actions workflow under QEMU
      (via mistral-vm-debian-hurd).
- [ ] Phase 1 : embedded C test suite `libmicrohttpd` v1 (Range, truncated
      responses, error codes, post-read SHA256) if not fully covered
      by the existing tests.

## 5. P2 — Parallel workstreams (after the MVP)

Two tracks advance in parallel: **1→2** (supervisor) and **1→3**
(network acquisition).

### Track A : supervisor (orchestrator 2 + data-base 2)
- [ ] inference-translator phase 0 : freeze of the JSON trio, `/inference`
      tree, remote mode (SSH, frames, keys), editor protocol ;
      `SPEC.md` + compilable skeleton.
- [ ] inference-translator phase 1 : `/inference` translator mounted, `write`
      of the prompt, URL extraction, `read` of `request`/`urls`/`task`/
      `status`, heuristic task detection ; `make check` green.
- [ ] orchestrator-translator phase 2 : supervisor (timeout, restart,
      failure log), parallelism, queue, resource limits ; every incident
      persisted in `incidents`.
- [ ] data-base-translator phase 2 : writing of `incidents`, read queries
      (`where`, `order`), navigation `/db/runs/<id>` and
      `/db/runs/<id>/instances`.
- [ ] Track A acceptance : a task survives the loss of one instance ; the
      run, its instances and the incident are read back in full from `/db`.

### Track B : network acquisition (orchestrator 3 + data-base 3)
- [ ] orchestrator-translator phase 3 : read of `/inference/request`,
      dynamic `httpfs` mounting, documented non-200 policy,
      content → vectors transformation, archiving in `training_data`
      before use.
- [ ] data-base-translator phase 3 : paginated contents, POSIX cursor,
      verified fingerprint, queries by date/status/absence in base
      (anti-duplicate before download).
- [ ] httpfs-translator end of phase 3 : validation of the cluster
      multi-node operation (one seek/Range cursor per open file and
      per reader, stacking without single-node topology).
- [ ] Track B acceptance : full task "prompt → URL → content → N networks
      → result" ; demo with a real URL and a 404, both
      traces in `training_data`, read back without network.

## 6. P3 — Replayability and interface (after tracks A and B)

- [ ] data-base-translator phase 4 : export of replayable streams, per-topology
      statistics in SQL, bounded pagination.
- [ ] orchestrator-translator phase 4 : `replay` and `history` commands,
      replay from archived data (network cut), history of
      `run_instances`.
- [ ] inference-translator phase 2 : `inference` client (banner, multi-line
      termios input, `$VISUAL`/`$EDITOR` → nano → vi, commands
      `/editor`, `/task`, `/submit`, `/status`, `/quit`, narration).
- [ ] inference-translator phase 3 : 256-color ANSI, coloring
      (URLs, JSON), animations (spinner, typewriter), streaming of
      `status`/`result` ; `NO_COLOR` and non-TTY outputs respected.
- [ ] inference-translator phase 4 : end to end with the orchestrator
      (depends on phases 1–3 on both sides).
- [ ] Acceptance : replay an orchestrator phase 3 task from `/db`
      only ; same prompt via the UI and via pure `tee`/`cat`.

## 7. P4 — Remote mode and improvement loop

- [ ] data-base-translator phase 5 : SSH key registry (`users`,
      `access_keys`, `auth_failures`), SHA-256 fingerprint, revocation by
      date, navigation `/db/users`, `/db/access_keys`.
- [ ] inference-translator phase 5 : `inference-serveur` per SSH session,
      `hello`/`request`/`status`/`result`/`error` frames, generation
      of `authorized_keys` from the registry, `inference --remote`.
- [ ] Acceptance : same result locally and remotely (only `--remote`
      changes) ; revoked key blocked without affecting the others ; refusals
      logged ; no private key in the database.
- [ ] orchestrator-translator phase 5 : per-instance scores, learned
      weighted aggregation, automatic topology selection ; possible
      additions to neuron-translator (`stats`, seed).
- [ ] inference-translator phase 6 : session history, `history`/`replay`
      client-side commands, consistent with `/orchestrate`.

## 8. P5 — Hardening and v1.0 (all repositories)

- [ ] httpfs-translator phase 4 : test migration to `libmicrohttpd` v2,
      multi-task/multi-user (one cursor per reader, locks, no serialized
      global state), Mach IPC optimization (zero copy).
- [ ] data-base-translator phase 6 : automatic reconnection, documented
      read-only mode, bounded queries, throwaway PostgreSQL tests + load,
      Hurd CI, docs ; **v1.0**.
- [ ] orchestrator-translator phase 6 : load tests (100+ instances),
      Hurd CI, docs ; **v1.0**.
- [ ] inference-translator phase 7 : pseudo-terminal tests, local-loop test
      sshd, Hurd CI, docs (`interface.md`, `remote.md`,
      `architecture.md`) ; **v1.0**.

## 9. Cross-cutting rules (reminders from the PLAN.md files)

- C23 / POSIX.1-2008, `trivfs` for the MVPs then `netfs`.
- Homemade harness (`CHECK`, `make check`), zero external framework.
- Zero allocation in the hot paths.
- SQL/HTTP errors ≠ POSIX errors : readable statuses (`duplicate`,
  `empty`, `invalid`, non-200 codes).
- Contracts frozen in phase 0, cross-reviewed between repositories ; a
  translator never knows the binaries of its neighbors, only the mount
  points.
- CI under QEMU GNU/Hurd driven by `mistral-vm-debian-hurd`.
