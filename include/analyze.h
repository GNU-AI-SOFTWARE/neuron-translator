/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */

/* analyze.h — analyse sémantique d'un prompt pour le classement des
 * réponses (commande « analyze <texte> » du nœud /llm<N>).
 *
 * Le but : extraire la SIGNATURE de la demande (classe d'erreur,
 * numéro de ligne, langage, présence de code, intention) afin qu'un
 * retriever puisse classer les réponses pertinentes AU-DESSUS des
 * réponses génériques « positives ».  C23/POSIX pur, aucune allocation.
 */

#ifndef NEURON_ANALYZE_H
#define NEURON_ANALYZE_H

#include <stdbool.h>
#include <stddef.h>

#define ANALYZE_INTENT_MAX   16
#define ANALYZE_ERROR_MAX    64
#define ANALYZE_LANG_MAX     16

/* Résultat d'analyse d'un prompt. */
struct neuron_analysis
  {
    char intent[ANALYZE_INTENT_MAX];   /* debug|explain|code|question */
    char error_class[ANALYZE_ERROR_MAX]; /* ex. "syntaxerror", "" sinon */
    long line;                        /* ligne d'erreur (0 = absente) */
    char language[ANALYZE_LANG_MAX];    /* python|sh|json|text */
    bool has_code;                    /* def/import/class/``` présents */
    bool has_error;                    /* une classe Error/Exception nommée */
    double score_boost;               /* bonus de classement pour le retriever */
  };

/* Analyse TEXT (non NUL requis : longueur implicite) dans OUT.
 * Retourne 0 si analysé, -1 si TEXT est NULL/vide. */
int neuron_analyze (const char *text, struct neuron_analysis *out);

/* Sérialise A en une ligne JSON dans BUF (NUL exclu). Retourne la
 * longueur écrite, 0 si le tampon est trop petit. */
size_t neuron_analysis_json (const struct neuron_analysis *a,
                            char *buf, size_t cap);

/* Dernière analyse produite par la commande « analyze » (chaîne vide
 * tant qu'aucune analyse n'a été faite).  Utilisée par network_status. */
const char *analyze_last_output (void);
void analyze_set_last (const char *json);

#endif /* NEURON_ANALYZE_H */
