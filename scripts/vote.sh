# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

#!/bin/sh
# vote.sh — population vote: send the same input to N mounted neurons
# (/llm1..N) and aggregate their outputs as a weighted mean (the
# redundancy of cortical columns).  Usage:
#   scripts/vote.sh "v1,v2,..." [N] [weights]
# Example:
#   scripts/vote.sh "0.5,0.3,0.8,0.1" 4 "1,2,1,1"
# Reads each /llmK "Output:" section, averages per output index.
# Pure POSIX + awk: no dependency.
set -eu

INPUT=${1:?usage: vote.sh "v1,v2,..." [N] [weights]}
N=${2:-4}
WEIGHTS=${3:-""}

# default weights: uniform
if [ -z "$WEIGHTS" ]; then
    WEIGHTS=$(awk -v n="$N" 'BEGIN{for(i=1;i<=n;i++)printf "%s1",(i>1?",":"")}')
fi

i=1
while [ "$i" -le "$N" ]; do
    node=/llm$i
    [ -e "$node" ] || { i=$((i + 1)); continue; }
    # one command per write
    printf 'input %s\n' "$INPUT" > "$node"
    i=$((i + 1))
done

# collect outputs and average per index
awk -v n="$N" -v w="$WEIGHTS" '
BEGIN {
    split(w, W, ","); sw = 0;
    for (i = 1; i <= n; i++) sw += W[i] + 0;
    if (sw <= 0) sw = 1;
}
FNR == 1 { inst++; }
/^ +\[[0-9]+\]: / {
    t = $1; gsub(/[\[\]:]/, "", t); idx = t + 0; val = $2 + 0;
    sum[idx] += (W[inst] + 0) * val;
    if (max < idx) max = idx;
}
END {
    printf "vote over %d instance(s), weighted mean:\n", inst;
    for (i = 0; i <= max; i++)
        printf "  [%d]: %.6f\n", i, sum[i] / sw;
}' $(for i in $(seq 1 "$N"); do echo "/llm$i"; done 2>/dev/null) 2>/dev/null \
  || echo "vote.sh: no /llm mounted (mount them with settrans first)"
