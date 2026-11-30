/* SPDX-License-Identifier: GPL-3.0-or-later */
/* fuzz_nn.c — phase E6/D4 fuzz driver for the .nn loader: feed one
 * (mutated) file to network_load(); the contract is "no crash, clean
 * errno only".  Exit 0 whatever the load result; a crash (signal) is
 * caught by the fuzz.sh wrapper. */

#include "neuron.h"
#include "commands.h"
#include <stdio.h>
#include <string.h>

int
main (int argc, char *argv[])
{
  if (argc != 2)
    {
      fprintf (stderr, "usage: %s <file.nn>\n", argv[0]);
      return 2;
    }
  CompactNeuralNetwork net = {0};
  (void) network_load (&net, argv[1]);   /* EINVAL/ENOMEM/... are fine */
  if (net.initialized)
    {
      /* a loaded network must still answer commands and free cleanly */
      (void) network_command (&net, "reset", 5);
      (void) network_command (&net, "input 1,2,3", 10);
    }
  network_free (&net);
  return 0;
}
