<!--
SPDX-License-Identifier: GPL-3.0-or-later
SPDX-FileCopyrightText: 2026 Claire Ivanenka <claire@gnu-ai.org>

This file is part of the Neuron Translator and is free software:
you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.
-->

# CHANGELOG — Neuron Translator

Format « Keep a Changelog », versionnage sémantique. Le format `.nn`
est un contrat gelé : toute évolution passe par un bump de version de
format (v2 → v3 → v4 → v5), jamais silencieuse.

## [0.1.2] — 2026-11-30

## [Unreleased]

### Ajouté (post-0.1.2)

- **Format `.nn` v5 (C2)** : payload v4 + trailer `TRN5` 48 octets
  (lr, epochs, loss finale, timestamp) ; commande `traininfo
  <lr> <epochs> <loss>` ; ligne `Trained (v5):` dans l'état du nœud ;
  v2/v3/v4 restent chargeables, v1 et mauvais trailer rejetés
- fuzz : seed v5 + seeds de commandes hostiles (5 drivers, 0 crash)
- fix : `fuzz_nn`/`fuzz_cmd` retirés de TESTS (drivers fuzz.sh)
