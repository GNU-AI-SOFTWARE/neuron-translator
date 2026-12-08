/* SPDX-License-Identifier: GPL-3.0-or-later */
/* test_slice.c — phase E3: the `slice A:B` command shards the forward
 * pass.  A model chained across two slices (1:2 then 3:3) must produce
 * exactly the same output as one full forward pass on the first pass
 * (all previous states are zero, so the leaky integration agrees). */

#include "neuron.h"
#include "commands.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CMD(n, str) network_command ((n), (str), strlen (str))

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf ("FAIL: %s\n", msg); failures++; } \
} while (0)

int
main (void)
{
    /* Weights are deterministic per topology, so two networks built
     * with the same topology are identical: one runs the full forward,
     * the other the sharded chain (each on its FIRST pass, so leaky
     * state starts at zero on both). */
    CompactNeuralNetwork net = {0};
    CompactNeuralNetwork ref = {0};

    CHECK (CMD (&ref, "topology 4,6,5,3") == 0, "ref topology 4,6,5,3");
    CHECK (CMD (&ref, "input 0.1,0.2,0.3,0.4") == 0, "ref full input");
    float full[3];
    memcpy (full, ref.output_buffer, sizeof full);

    CHECK (CMD (&net, "topology 4,6,5,3") == 0, "topology 4,6,5,3");

    /* Invalid slices are rejected. */
    CHECK (CMD (&net, "slice 0:2") == EINVAL, "slice 0:2 rejected");
    CHECK (CMD (&net, "slice 2:1") == EINVAL, "slice 2:1 rejected");
    CHECK (CMD (&net, "slice 1:4") == EINVAL, "slice beyond last layer rejected");
    CHECK (CMD (&net, "slice 1") == EINVAL, "malformed slice rejected");

    /* Shard 1: layers 1..2, input width 4, output width 5. */
    CHECK (CMD (&net, "slice 1:2") == 0, "slice 1:2 accepted");
    CHECK (net_slice_in_size (&net) == 4, "slice 1:2 input width 4");
    CHECK (net_slice_out_size (&net) == 5, "slice 1:2 output width 5");
    CHECK (CMD (&net, "input 0.1,0.2,0.3,0.4") == 0, "shard 1 input");
    float mid[5];
    memcpy (mid, net.output_buffer, sizeof mid);

    /* Shard 2: layer 3 only, input width 5 (layer 2), output width 3. */
    CHECK (CMD (&net, "slice 3:3") == 0, "slice 3:3 accepted");
    CHECK (net_slice_in_size (&net) == 5, "slice 3:3 input width 5");
    CHECK (net_slice_out_size (&net) == 3, "slice 3:3 output width 3");
    char line[256];
    snprintf (line, sizeof line, "input %f,%f,%f,%f,%f",
              mid[0], mid[1], mid[2], mid[3], mid[4]);
    CHECK (CMD (&net, line) == 0, "shard 2 input");

    for (int i = 0; i < 3; i++)
        CHECK (fabsf (net.output_buffer[i] - full[i]) < 1e-6f,
               "sharded output matches full forward");

    /* slice full restores the whole range. */
    CHECK (CMD (&net, "slice full") == 0, "slice full accepted");
    CHECK (net_slice_first (&net) == 1 && net_slice_last (&net) == 3,
           "slice full restores 1:3");
    CHECK (net_slice_out_size (&net) == 3, "slice full output width 3");

    /* Regression (agent review C1/C2): a slice whose output layer is
     * wider than the final layer used to overflow the output buffer
     * (topo 5,100,5 + "slice 1:2" wrote 100 floats past a 5-float
     * buffer).  The I/O buffers are now sized to the widest layer. */
    CompactNeuralNetwork wide = {0};
    CHECK (CMD (&wide, "topology 5,100,5") == 0, "topology 5,100,5");
    CHECK (CMD (&wide, "slice 1:1") == 0, "slice 1:1 on wide mid layer accepted");
    CHECK (net_slice_out_size (&wide) == 100, "slice 1:1 output width 100");
    CHECK (CMD (&wide, "input 0.1,0.2,0.3,0.4,0.5") == 0, "wide slice input");
    CHECK (CMD (&wide, "slice 2:2") == 0, "slice 2:2 accepted");
    CHECK (net_slice_in_size (&wide) == 100, "slice 2:2 input width 100");
    network_free (&wide);

    network_free (&net);
    network_free (&ref);
    if (failures) {
        printf ("test_slice: %d FAILURES\n", failures);
        return 1;
    }
    printf ("test_slice: OK\n");
    return 0;
}
