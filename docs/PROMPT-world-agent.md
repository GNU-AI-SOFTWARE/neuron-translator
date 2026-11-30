# Prompt — Mode « world agent » pour la phase LLM (GNU AI)

> Prompt à fournir tel quel à un agent de codage pour implémenter le mode
> « world agent » de la phase LLM. Aligné sur `PLAN.md` (phase 4) de ce dépôt
> et sur `docs/prochaines-phases.md` du dépôt central `GNU-AI-SOFTWARE`.

## 1. Mission

Transformer le nœud `/llm<N>` (phase LLM : mini-transformeur génératif
byte-level, PR « llm-generatif ») en un **agent « world agent »** : une IA
générative qui perçoit le système GNU/Hurd comme son « monde » et agit dessus
via des outils, au lieu de produire seulement du texte.

Inspiration : les patterns d'agents de Mistral (boucle tool-calling / ReAct,
schéma JSON de *function calling*, planification en étapes).
**Aucune ligne de code de Mistral ne doit être copiée** — les idées générales
(boucle perception → plan → action → observation) ne sont pas protégeables,
le code l'est. Le code produit est **original** et licencié
**AGPL-3.0-or-later** (en-têtes `SPDX-License-Identifier`), licence également
acceptable pour tout composant exposé en réseau.

## 2. Contexte projet (ne rien réinventer)

- **neuron-translator** (ce dépôt) : nœud `/llm<N>`, commandes texte
  (`load`, `input`, `save`, `slice A:B`), format `.nn` v2/v3/v4,
  vectorisation `inf_text_to_vector` et section `Output:` en lecture.
- **orchestrator-translator** : `/orchestrate` en JSON ligne — `run`, `watch`,
  `shard`, `replay`, `autolearn`, `conversation`, `history`, `status`,
  `metrics` ; file FIFO persistée (16) ; `replay` après crash.
- **data-base-translator** : `/db` — tables `runs`, `run_instances`,
  `training_data`, `feedback`, `models`, `aggregator_state`, `ingest_jobs` ;
  protocole `{"table": ..., "row"/"select": ...}`.
- **httpfs-translator** : `/web/<url>` (GET, Range, `…/status`) et binaire
  `gnuai-api` (HTTP/JSON : `POST /run /watch /shard /replay /autolearn
  /conversation /feedback`, `GET /status /history /health /metrics`).
- **inference-translator** : client `inference`, `/entrainement --train`,
  `/good` `/bad`, `/stats` (flotte /llm1..32).
- **VM** : `mistral-vm-debian-hurd` (QEMU) ; seuils de perf dans
  `GNU-AI-SOFTWARE/docs/BENCHMARKS.md`.

## 3. Comportement attendu du world agent

Boucle agent bornée :

1. **Percevoir** — lire l'état du monde (fichiers Hurd, `/db/status`,
   `status`/`metrics` de `/orchestrate`, `/web/<url>/status`).
2. **Planifier** — décomposer l'objectif en étapes, format JSON.
3. **Agir** — émettre un appel d'outil (*function calling*) : un seul outil
   par tour, schéma JSON strict.
4. **Observer** — lire le résultat de l'outil, l'ajouter au contexte, boucler.
5. **Terminer** — réponse finale en texte + archivage dans
   `/db/training_data` (source `agent://`).

Outils exposés (schéma JSON : nom + arguments) :

- `fs_read(path)`, `fs_write(path, content)`, `fs_list(path)` — via les
  translators Hurd (read/write POSIX sur les nœuds).
- `db_select(table, filter)`, `db_insert(table, row)` — via `/db`.
- `orchestrate(command_json)` — proxy vers `/orchestrate` ou `gnuai-api`.
- `web_get(url)` — via httpfs `/web/<url>` (GET uniquement).
- `shell(cmd)` — dans la VM Hurd uniquement, avec allowlist de commandes.
- `llm_reply(prompt)` — inférence sur `/llm<N>` (pas d'appel agent depuis
  l'agent : récursion interdite).

## 4. Contraintes fortes

- **Sandbox** : aucun trafic réseau hors boucle locale / VM ; aucun secret
  (clés, tokens, `.env`) dans les logs, commits ou prompts.
- **Contrat gelé** : aucune modification des poids pendant l'inférence ;
  l'entraînement reste externe (trainer `train-from-db.py`, `.nn` v5).
- **Bornes** : nombre max d'itérations (défaut 16), timeout par outil ; la
  file FIFO existante gère la concurrence (un run soumis pendant un run actif
  est mis en file, jamais rejeté `busy`).
- **Déterminisme** : mêmes entrées → mêmes sorties (graine fixée), rejouable
  via `replay`.
- **Robustesse** : chaque action agent est persistée dans `/db` avant
  exécution (reprise sur crash), couverte par le fuzz E6 (0 crash, rejets
  `EINVAL` propres uniquement).

## 5. Livrables

- Mode `agent` sur le nœud `/llm` (commande `agent <objectif>`) + schéma
  JSON des outils documenté.
- Tests : `tests/test_agent.sh` (hôte) + scénario E2E VM QEMU
  (`tests/test_agent_vm.sh`) — tâche « lis `/web/.../status`, écris le
  résultat dans `/db`, réponds » résolue en ≤ 8 tours.
- Fuzz des messages et appels d'outils agent (driver `fuzz_agent`) : 0 crash.
- Benchmarks : latence d'un tour agent < 2 s sur VM, aucune régression du
  forward (seuils `docs/BENCHMARKS.md`).
- Docs : `docs/WORLD-AGENT.md` (architecture, schéma des outils, sécurité) +
  entrées dans `PLAN.md` (phase 4) et `docs/prochaines-phases.md` du dépôt
  central.

## 6. Critères d'acceptation

- [ ] `make check` vert sur hôte et VM Hurd (tests existants 26/26 + tests agent).
- [ ] Scénario E2E : objectif → ≤ 16 tours → outils appelés dans l'ordre
  attendu → résultat persisté dans `/db` → `replay` rejoue à l'identique.
- [ ] 0 crash en fuzz (2000 mutations), rejets propres uniquement.
- [ ] Aucune régression de perf (forward dense < 200 µs, run 32 < 10 s).
- [ ] En-têtes `SPDX-License-Identifier: AGPL-3.0-or-later` sur tout fichier
  nouveau ; aucun code copié de Mistral ou d'ailleurs.
- [ ] Aucun secret, aucune URL externe, aucune donnée personnelle dans le
  code, les tests ou les logs.

## 7. Interdictions

- Ne pas copier de code de Mistral (ou autre) : inspiration conceptuelle
  uniquement, code original.
- Ne pas exposer le bac à sable (pas de tunnel, pas d'écoute publique, pas de
  sortie réseau externe).
- Ne pas modifier les poids en inférence ; ne pas casser les contrats gelés
  (`.nn` v2/v3/v4 chargeables, protocoles `/db` et `/orchestrate`).
- Ne pas committer de binaires, de clés ou de fichiers `.env`.
