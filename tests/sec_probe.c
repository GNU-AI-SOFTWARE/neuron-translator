/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sec_probe.c — security test driver: feed ONE hostile input to the
 * parser under test and answer with EXACTLY ONE line of JSON on stdout,
 * always exiting 0.  A crash (signal) or a hang is caught by the
 * test_security.sh wrapper (exit >= 128 / timeout), never hidden here.
 *
 * Usage:
 *   sec_probe nn  <file>   load a hostile .nn model, then poke it
 *   sec_probe llm <file>   load a hostile .llm model, then decode+gen
 *   sec_probe cmd <file>   run the raw bytes of <file> as ONE command
 *                          (NUL bytes allowed) on a live default net
 *
 * The JSON line is fixed-format with integer fields only, so it is
 * always a single readable JSON document.
 */

#include "neuron.h"
#include "commands.h"
#include "llm.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Read a whole file (bounded); returns NULL on error. */
static char *
read_all (const char *path, size_t *len)
{
  FILE *f = fopen (path, "rb");
  if (!f)
    return NULL;
  if (fseek (f, 0, SEEK_END) != 0) { fclose (f); return NULL; }
  long sz = ftell (f);
  if (sz < 0 || sz > 8 * 1024 * 1024) { fclose (f); errno = EMSGSIZE; return NULL; }
  rewind (f);
  char *buf = malloc ((size_t) sz + 1);
  if (!buf) { fclose (f); return NULL; }
  if (sz > 0 && fread (buf, 1, (size_t) sz, f) != (size_t) sz)
    {
      free (buf);
      fclose (f);
      errno = EIO;
      return NULL;
    }
  fclose (f);
  buf[sz] = '\0';
  *len = (size_t) sz;
  return buf;
}

/* Emit the one-and-only JSON answer line. */
static void
report (const char *mode, const char *result, int err, size_t inlen)
{
  printf ("{\"mode\":\"%s\",\"result\":\"%s\",\"errno\":%d,\"inlen\":%zu}\n",
          mode, result, err, inlen);
}

static int
probe_nn (const char *path)
{
  CompactNeuralNetwork net = {0};
  errno = 0;
  if (network_load (&net, path))
    {
      /* a loaded model must still answer commands and free cleanly */
      (void) network_command (&net, "reset", 5);
      (void) network_command (&net, "input 1,2,3", 10);
      char *st = NULL;
      size_t stl = 0;
      (void) network_status (&net, &st, &stl);
      free (st);
      report ("nn", "loaded", 0, 0);
    }
  else
    {
      report ("nn", "error", errno ? errno : EINVAL, 0);
    }
  network_free (&net);
  return 0;
}

static int
probe_llm (const char *path)
{
  LlmModel m = {0};
  if (llm_init (&m) != 0)
    {
      report ("llm", "error", errno ? errno : ENOMEM, 0);
      return 0;
    }
  errno = 0;
  if (llm_load (&m, path) != 0)
    {
      report ("llm", "error", errno ? errno : EINVAL, 0);
      llm_free (&m);
      return 0;
    }
  /* decode the first merge id (file-controlled table: may be cyclic)
   * and run a few generation steps — must not crash */
  char out[256];
  if (m.n_merges > 0)
    {
      uint16_t id = LLM_TOK_FIRST_MERGE;
      (void) llm_decode (&m, &id, 1, out, sizeof out);
    }
  (void) llm_generate_ex (&m, "abc", out, sizeof out, 4, 0.8, 8, 0.9, 1);
  report ("llm", "loaded", 0, 0);
  llm_free (&m);
  return 0;
}

static int
probe_cmd (const char *path)
{
  size_t len = 0;
  char *buf = read_all (path, &len);
  if (!buf)
    {
      report ("cmd", "error", errno ? errno : EIO, 0);
      return 0;
    }
  CompactNeuralNetwork net = {0};
  (void) network_command (&net, "topology 4,6,5,3", 16);
  errno = 0;
  int e = network_command (&net, buf, len);
  report ("cmd", e == 0 ? "ok" : "error", e, len);
  network_free (&net);
  free (buf);
  return 0;
}

int
main (int argc, char *argv[])
{
  if (argc != 3)
    {
      fprintf (stderr, "usage: %s <nn|llm|cmd> <file>\n", argv[0]);
      return 2;
    }
  if (!strcmp (argv[1], "nn"))
    return probe_nn (argv[2]);
  if (!strcmp (argv[1], "llm"))
    return probe_llm (argv[2]);
  if (!strcmp (argv[1], "cmd"))
    return probe_cmd (argv[2]);
  fprintf (stderr, "sec_probe: unknown mode %s\n", argv[1]);
  return 2;
}
