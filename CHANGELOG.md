<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

This file is part of the Neuron Translator and is free software:
you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.
-->

# CHANGELOG — Neuron Translator

Format « Keep a Changelog », versionnage sémantique. Le format `.nn`
est un contrat gelé : toute évolution passe par un bump de version de
format (v2 → v3 → v4 → v5), jamais silencieuse.

## [0.2.2] — 2026-12-21

## [0.2.0] — 2026-12-08

### Fixed
- `slice A:B` ne peut plus déborder les buffers I/O (dimensionnés à la couche la plus large) ; validation de la plage demandée
- fichiers `.nn` v4 : `total_rec_weights` doit égaler `dst*src` (lecture OOB sinon)
- `llm_forward`/`llm_train`/`llm_loss` rejettent les ids >= LLM_VOCAB et bornent n à LLM_TRAIN_SEQ ; comparaison du sceau SHA-256 en temps constant
- plafonnement de l'allocation `rec_weights` ; libération des poids au remplacement de modèle

## [0.1.2] — 2026-11-30

## [Unreleased]

### Ajouté — phase 1.5 (feuille de route Vsora) : sharding pipeline du transformer

- `llm_slice(lo,hi)` + `llm_forward_step_x(xin, id, pos)` : forward
  incrémental restreint à une plage de blocs, le vecteur hidden (D=32)
  passé entre shards ; `llm_hidden_row`, `llm_sample_row0`
- commandes nœud : `llm slice A:B`, `llm kvreset`, `llm step <pos> token|vec`,
  `llm sample`, `llm tok2text` ; statut publie `LLM hidden (last):` (%.9g,
  round-trip float32 exact) et `LLM next:`
- test_llm.c : pipeline split == forward complet (diff max 0)

### Ajouté — phase 1.4 (feuille de route Vsora) : `.llm` v3 scellé et transactionnel

- **SHA-256 interne** (`src/sha256.c`, FIPS 180-4, testé sur le vecteur « abc »)
- **`.llm` v3** : header + payload (params + table BPE) + trailer
  `traininfo` (lr, epochs, loss, timestamp) + digest SHA-256 du tout ;
  `llm_save` écrit v3, `llm_load` accepte v1/v2/v3
- **Chargement transactionnel** : le fichier est lu et vérifié en entier
  AVANT de toucher au modèle — en cas d'erreur (checksum EINVAL,
  troncature EIO, > 64 Mio EFBIG) le modèle est inchangé
- `llm_train` enregistre le traininfo ; test_llm.c : +9 tests
  (vecteur SHA, round-trip v3, corruption, troncature, v1/v2 legacy)
- **fuzz `.llm`** : `tests/fuzz_llm.c` + seeds v1/v2/v3 dans `fuzz.sh`
  (mutations ×300/driver) — 0 crash, rejets propres, contrat
  transactionnel vérifié par le driver

### Ajouté — phase 1.1 (feuille de route Vsora) : cœur LLM moderne

- **BPE** : `llm_bpe_train` (merges gloutons déterministes), `llm_bpe_install`,
  `llm_encode`/`llm_decode`, vocab 8k (ids 0..255 bytes, 256..258 contrôle,
  259+ merges) ; commande nœud `bpe <corpus> <n_merges>`
- **KV-cache + décodage streaming** : `llm_forward_step` (forward incrémental
  O(pos), identique au forward complet — test à 1e-5, diff mesurée 0),
  contexte **4k** (`LLM_MAX_SEQ` 64 → 4096), fenêtre d'entraînement
  `LLM_TRAIN_SEQ` 256 pour borner le scratch
- **top-k / top-p** : `llm_generate_ex` (température + top-k + nucleus),
  commande nœud `genx <temp> <topk> <topp> <max> <seed> <prompt...>`
- **`.llm` v2** : table BPE persistée (rétrocompatible v1 en lecture)
- `test_llm.c` : +8 tests (BPE round-trip, KV==full, top-k==argmax,
  contexte 4k, v2 round-trip) — 6/6 `make check` hôte et VM Hurd


### Ajouté (post-0.1.2)

- **Format `.nn` v5 (C2)** : payload v4 + trailer `TRN5` 48 octets
  (lr, epochs, loss finale, timestamp) ; commande `traininfo
  <lr> <epochs> <loss>` ; ligne `Trained (v5):` dans l'état du nœud ;
  v2/v3/v4 restent chargeables, v1 et mauvais trailer rejetés
- fuzz : seed v5 + seeds de commandes hostiles (5 drivers, 0 crash)
- fix : `fuzz_nn`/`fuzz_cmd` retirés de TESTS (drivers fuzz.sh)
