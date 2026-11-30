/* SPDX-License-Identifier: GPL-3.0-or-later */
/* fuzz_llm.c — phase 1.4 fuzz driver for the .llm loader (v1/v2/v3):
 * feed one (mutated) file to llm_load(); the contract is "no crash,
 * clean errno only, model untouched on error".  A crash (signal) is
 * caught by the fuzz.sh wrapper. */

#include "llm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int
main (int argc, char *argv[])
{
  if (argc != 2)
    {
      fprintf (stderr, "usage: %s <file.llm>\n", argv[0]);
      return 2;
    }
  LlmModel m = {0};
  if (llm_init (&m) != 0)
    return 0;
  /* snapshot the params to verify the transactional contract */
  float *snap = malloc (LLM_PARAM_FLOATS * sizeof (float));
  if (!snap)
    {
      llm_free (&m);
      return 0;
    }
  memcpy (snap, m.params, LLM_PARAM_FLOATS * sizeof (float));
  if (llm_load (&m, argv[1]) != 0)
    {
      /* on error the model must be byte-identical to the snapshot */
      if (memcmp (snap, m.params, LLM_PARAM_FLOATS * sizeof (float)) != 0)
        {
          fprintf (stderr, "fuzz_llm: model mutated by a failed load\n");
          free (snap);
          llm_free (&m);
          return 1;             /* contract violation, not a crash */
        }
    }
  else
    {
      /* a loaded model must still generate and free cleanly */
      char out[128];
      (void) llm_generate_ex (&m, "abc", out, sizeof out, 4,
                              0.0, 0, 1.0, 1);
    }
  free (snap);
  llm_free (&m);
  return 0;
}
