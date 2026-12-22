/* SPDX-License-Identifier: GPL-3.0-or-later */
/* SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org> */

/* analyze.c — analyse sémantique d'un prompt (commande « analyze »).
 *
 * Style Delannoy : C23, POSIX 2008, aucune allocation, tampons bornés.
 * L'analyse extrait la signature de la demande pour que le retriever
 * classe mieux : une erreur nommée (SyntaxError, ligne 29, python)
 * doit primer sur une réponse générique.
 *
 * score_boost = 8 * has_error + 5 * has_code + 3 * (intent == debug)
 */

#ifndef _POSIX_C_SOURCE
# define _POSIX_C_SOURCE 200809L
#endif

#include "analyze.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dernière analyse JSON servie (affichée par network_status). */
static char g_last_analysis[1024];

const char *
analyze_last_output (void)
{
  return g_last_analysis;
}

void
analyze_set_last (const char *json)
{
  if (json == NULL)
    {
      g_last_analysis[0] = '\0';
      return;
    }
  snprintf (g_last_analysis, sizeof g_last_analysis, "%s", json);
}

/* Copie bornée. */
static void
copy_bounded (char *dst, size_t cap, const char *src)
{
  snprintf (dst, cap, "%s", src);
}

/* Met TEXT en minuscules dans BUF (cap) — pour les recherches. */
static void
lowercase_into (const char *text, char *buf, size_t cap)
{
  size_t i = 0;
  for (; text[i] != '\0' && i + 1 < cap; i++)
    buf[i] = (char) tolower ((unsigned char) text[i]);
  buf[i] = '\0';
}

/* Cherche le premier jeton de LOW qui se termine par "error" ou
 * "exception" (ex. "syntaxerror") et le recopie dans OUT. Retourne
 * true si trouvé. */
static bool
find_error_class (const char *low, char *out, size_t cap)
{
  const char *s = low;
  while (*s != '\0')
    {
      while (*s != '\0' && !isalnum ((unsigned char) *s))
        s++;
      char tok[ANALYZE_ERROR_MAX];
      size_t tl = 0;
      while (*s != '\0' && isalnum ((unsigned char) *s)
             && tl < sizeof tok - 1)
        tok[tl++] = *s++;
      tok[tl] = '\0';
      while (*s != '\0' && isalnum ((unsigned char) *s))
        s++;                    /* jetons trop longs ignorés */
      bool is_err = (tl >= 5 && strcmp (tok + tl - 5, "error") == 0)
                    || (tl >= 9 && strcmp (tok + tl - 9, "exception") == 0);
      if (is_err)
        {
          copy_bounded (out, cap, tok);
          return true;
        }
    }
  return false;
}

/* Extrait « line N » / « ligne N » -> retourne N, ou 0. */
static long
find_line_number (const char *low)
{
  for (const char *q = low; (q = strstr (q, "line ")) != NULL; )
    {
      long v = strtol (q + 5, NULL, 10);
      if (v > 0)
        return v;
      q += 5;
    }
  for (const char *q = low; (q = strstr (q, "ligne ")) != NULL; )
    {
      long v = strtol (q + 6, NULL, 10);
      if (v > 0)
        return v;
      q += 6;
    }
  return 0;
}

int
neuron_analyze (const char *text, struct neuron_analysis *out)
{
  if (text == NULL || text[0] == '\0' || out == NULL)
    return -1;

  memset (out, 0, sizeof *out);
  out->line = 0;

  char low[8192];
  lowercase_into (text, low, sizeof low);

  /* --- intention ------------------------------------------------- */
  if (strstr (low, "debug") || strstr (low, "corrige")
      || strstr (low, "fix") || strstr (low, "bug")
      || strstr (low, "erreur") || strstr (low, "error"))
    copy_bounded (out->intent, sizeof out->intent, "debug");
  else if (strstr (low, "explique") || strstr (low, "pourquoi")
           || strstr (low, "explain") || strstr (low, "why"))
    copy_bounded (out->intent, sizeof out->intent, "explain");
  else if (strstr (low, "code") || strstr (low, "python")
           || strstr (low, "fonction") || strstr (low, "function")
           || strstr (low, "script") || strstr (low, "programme"))
    copy_bounded (out->intent, sizeof out->intent, "code");
  else
    copy_bounded (out->intent, sizeof out->intent, "question");

  /* --- signature d'erreur ----------------------------------------- */
  out->has_error = find_error_class (low, out->error_class,
                                      sizeof out->error_class);
  out->line = find_line_number (low);

  /* --- langage ----------------------------------------------------- */
  if (strstr (low, "python") || strstr (low, "def ")
      || strstr (low, "import ") || strstr (low, "```"))
    copy_bounded (out->language, sizeof out->language, "python");
  else if (strstr (low, "json") || text[0] == '{')
    copy_bounded (out->language, sizeof out->language, "json");
  else if (strstr (low, "sh ") || strstr (low, "$ ")
           || strstr (low, "bash"))
    copy_bounded (out->language, sizeof out->language, "sh");
  else
    copy_bounded (out->language, sizeof out->language, "text");

  /* --- présence de code -------------------------------------------- */
  out->has_code = strstr (low, "def ") != NULL
                  || strstr (low, "import ") != NULL
                  || strstr (low, "class ") != NULL
                  || strstr (low, "```") != NULL
                  || strstr (low, "python") != NULL;

  /* --- bonus de score pour le retriever ---------------------------- */
  out->score_boost = (out->has_error ? 8.0 : 0.0)
                     + (out->has_code ? 5.0 : 0.0)
                     + (strcmp (out->intent, "debug") == 0 ? 3.0 : 0.0);
  return 0;
}

size_t
neuron_analysis_json (const struct neuron_analysis *a, char *buf, size_t cap)
{
  if (a == NULL || buf == NULL || cap == 0)
    return 0;
  int n = snprintf (buf, cap,
                    "{\"intent\":\"%s\",\"error_class\":\"%s\",\"line\":%ld,"
                    "\"language\":\"%s\",\"has_code\":%s,\"has_error\":%s,"
                    "\"score_boost\":%.1f}",
                    a->intent, a->error_class, a->line, a->language,
                    a->has_code ? "true" : "false",
                    a->has_error ? "true" : "false",
                    a->score_boost);
  if (n < 0 || (size_t) n >= cap)
    return 0;
  return (size_t) n;
}
