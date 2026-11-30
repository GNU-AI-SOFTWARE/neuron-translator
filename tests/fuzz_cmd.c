/* SPDX-License-Identifier: GPL-3.0-or-later */
/* fuzz_cmd.c — phase E6/D4 fuzz driver for the command parser: every
 * line of the input file is one network_command() call.  The contract
 * is "no crash, EINVAL-style rejections only". */

#include "commands.h"
#include "neuron.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int
main (int argc, char *argv[])
{
  if (argc != 2)
    {
      fprintf (stderr, "usage: %s <file>\n", argv[0]);
      return 2;
    }
  FILE *f = fopen (argv[1], "rb");
  if (!f)
    return 2;
  CompactNeuralNetwork net = {0};
  /* a valid topology first so command parsing runs in a live net */
  (void) network_command (&net, "topology 4,6,5,3", 16);
  char *line = NULL;
  size_t cap = 0;
  ssize_t n;
  while ((n = getline (&line, &cap, f)) > 0)
    {
      while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r'))
        line[--n] = '\0';
      if (n > 0)
        (void) network_command (&net, line, (size_t) n);
    }
  free (line);
  fclose (f);
  network_free (&net);
  return 0;
}
