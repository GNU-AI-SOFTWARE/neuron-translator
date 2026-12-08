<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

This file is part of the Neuron Translator and is free software:
you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.
-->

# Mode « world agent » — où trouver le prompt d'implémentation

Décision d'architecture : le **world agent est codé dans
[orchestrator-translator](../orchestrator-translator)**, pas ici. Le LLM
(ce dépôt, nœuds `/llm<N>`, phase 4 de `PLAN.md`) n'est adressé que par
I/O POSIX sur les nœuds montés — ce qui le rend **scriptable par les
translators** : n'importe quel processus qui append sur `llm<N>.in` et
réécrit `llm<N>.out` peut piloter ou remplacer le LLM.

Le prompt d'implémentation, explicite et complet (contrat JSON de la
commande `{"command": "agent"}`, boucle percevoir → planifier → agir →
observer, allowlist d'outils, persistance `/db`, tests), est :

- **[orchestrator-translator/docs/PROMPT-world-agent.md](../orchestrator-translator/docs/PROMPT-world-agent.md)**
- avec les tests fournis : `orchestrator-translator/tests/test_agent.sh`
  (hôte, LLM scripté via les fichiers du translator en mode `dir:`) et
  `tests/test_agent_e2e.sh` (VM Hurd), plus la démo
  `scripts/agent-demo.sh`.

Règles de licence communes : code 100 % original (inspiration conceptuelle
des patterns d'agents de Mistral, **aucune ligne copiée**), en-têtes
`SPDX-License-Identifier: GPL-3.0-or-later` sur les fichiers nouveaux.
