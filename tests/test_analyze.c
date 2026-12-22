/* SPDX-License-Identifier: GPL-3.0-or-later */
/* test_analyze.c — tests unitaires du module d'analyse sémantique. */

#include "analyze.h"

#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (cond) printf("ok   - %s\n", msg); \
    else { printf("KO   - %s\n", msg); failures++; } \
} while (0)

int
main (void)
{
  struct neuron_analysis a;
  char js[512];

  /* Cas réel : transcript avec SyntaxError ligne 29 + code python */
  const char *q = "python3 test2.py -> File \"test2.py\", line 29\n"
                  "    return response\nSyntaxError: 'return' outside function\n"
                  "debug la ligne 29";
  CHECK (neuron_analyze (q, &a) == 0, "analyse du transcript");
  CHECK (strcmp (a.intent, "debug") == 0, "intention=debug");
  CHECK (strcmp (a.error_class, "syntaxerror") == 0, "classe=SyntaxError");
  CHECK (a.line == 29, "ligne=29");
  CHECK (strcmp (a.language, "python") == 0, "langage=python");
  CHECK (a.has_code && a.has_error, "has_code && has_error");
  CHECK (a.score_boost == 8.0 + 5.0 + 3.0, "score_boost=16.0");
  CHECK (neuron_analysis_json (&a, js, sizeof js) > 0, "JSON produit");
  CHECK (strstr (js, "\"error_class\":\"syntaxerror\"") != NULL, "JSON contient la classe");
  CHECK (strstr (js, "\"line\":29") != NULL, "JSON contient la ligne");
  CHECK (strstr (js, "\"score_boost\":16.0") != NULL, "JSON contient le boost");

  /* Cas simple question texte */
  CHECK (neuron_analyze ("bonjour, explique la météo", &a) == 0, "analyse question");
  CHECK (strcmp (a.intent, "explain") == 0, "intention=explain");
  CHECK (!a.has_error && a.line == 0, "pas d'erreur ni ligne");
  CHECK (strcmp (a.language, "text") == 0, "langage=text");
  CHECK (a.score_boost == 0.0, "boost nul sans erreur ni code");

  /* Entrées invalides */
  CHECK (neuron_analyze (NULL, &a) == -1, "NULL refusé");
  CHECK (neuron_analyze ("", &a) == -1, "vide refusé");

  printf (failures == 0 ? "\nTous les tests passent.\n" : "\n%d échec(s).\n",
          failures);
  return failures;
}
