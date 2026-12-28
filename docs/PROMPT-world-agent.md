<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

This file is part of the Neuron Translator and is free software:
you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.
-->

# "world agent" mode — where to find the implementation prompt

Architecture decision: the **world agent is implemented in
[orchestrator-translator](../orchestrator-translator)**, not here. The LLM
(this repository, `/llm<N>` nodes, phase 4 of `PLAN.md`) is addressed only
via POSIX I/O on the mounted nodes — which makes it **scriptable by the
translators**: any process that appends to `llm<N>.in` and rewrites
`llm<N>.out` can drive or replace the LLM.

The implementation prompt, explicit and complete (JSON contract of the
`{"command": "agent"}` command, perceive → plan → act → observe loop,
tool allowlist, `/db` persistence, tests), is:

- **[orchestrator-translator/docs/PROMPT-world-agent.md](../orchestrator-translator/docs/PROMPT-world-agent.md)**
- with the provided tests: `orchestrator-translator/tests/test_agent.sh`
  (host, scripted LLM via the translator files in `dir:` mode) and
  `tests/test_agent_e2e.sh` (Hurd VM), plus the demo
  `scripts/agent-demo.sh`.

Common licensing rules: 100 % original code (conceptual inspiration from
Mistral's agent patterns, **no line copied**), `SPDX-License-Identifier:
GPL-3.0-or-later` headers on new files.
