# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

#!/bin/sh
# fuzz.sh — phase E6/D4: mutation fuzz of the .nn loader (fuzz_nn) and
# the command parser (fuzz_cmd).  Seeds are valid inputs; a python3
# helper mutates bytes.  Any crash (exit status >= 128, i.e. signal)
# fails the test.  ITERS mutations per driver (default 300; set
# ITERS=100000 for a long soak).
set -u
cd "$(dirname "$0")/.."

NN=tests/fuzz_nn
CMD=tests/fuzz_cmd
LLM=tests/fuzz_llm
[ -x "$NN" ] && [ -x "$CMD" ] && [ -x "$LLM" ] || { echo "fuzz: SKIP: drivers not built"; exit 77; }
command -v python3 >/dev/null 2>&1 || { echo "fuzz: SKIP: no python3"; exit 77; }

ITERS=${ITERS:-300}
TMPD=$(mktemp -d /tmp/neuron-fuzz-XXXXXX)
trap 'rm -rf "$TMPD"' EXIT

# --- seeds ------------------------------------------------------------
python3 - "$TMPD" <<'PYEOF'
import struct, sys, os
d = sys.argv[1]
# a valid dense v2 .nn: magic, version, 32-byte topology block, then
# offsets + weights/biases for topology 4,6,5,3
lc = 4
sizes = [4, 6, 5, 3] + [0] * 4
topo = struct.pack('<B', lc) + struct.pack('<8H', *sizes) \
     + struct.pack('<HH', sizes[0], sizes[-1]) + struct.pack('<f', -65.0) + b'\x00' * 7
assert len(topo) == 32
tn = sum(sizes[:lc]); tw = sum(sizes[i] * sizes[i-1] for i in range(1, lc)); tb = sum(sizes[1:lc])
lo = [0]
for i in range(1, lc):
    lo.append(lo[-1] + sizes[i-1])
wo = [0]
for i in range(1, lc):
    wo.append(wo[-1] + sizes[i] * sizes[i-1])
bo = [0]
for i in range(1, lc):
    bo.append(bo[-1] + sizes[i])
data = struct.pack('<IH', 0x4E455552, 2) + topo \
     + struct.pack('<QQQ', tn, tw, tb) \
     + struct.pack('<%dQ' % lc, *lo) \
     + struct.pack('<%dQ' % (lc - 1), *wo[1:]) \
     + struct.pack('<%dQ' % lc, *bo) \
     + struct.pack('<%df' % tn, *([-65.0] * tn)) \
     + struct.pack('<%df' % tw, *([0.01] * tw)) \
     + struct.pack('<%df' % tb, *([0.0] * tb))
open(os.path.join(d, 'seed.nn'), 'wb').write(data)
# valid v4 (bio) header too: version 4
open(os.path.join(d, 'seed4.nn'), 'wb').write(
    struct.pack('<IH', 0x4E455552, 4) + topo + data[38:])
# sparse v3 magic+version only (deep parse of the v3 header)
open(os.path.join(d, 'seed3.nn'), 'wb').write(
    struct.pack('<IH', 0x4E455552, 3) + b'\x10' * 64)
# v5: v4 payload with a valid TRN5 training trailer appended
_v4 = open(os.path.join(d, 'seed4.nn'), 'rb').read()
open(os.path.join(d, 'seed5.nn'), 'wb').write(
    struct.pack('<IH', 0x4E455552, 5) + _v4[6:]
    + struct.pack('<IHH', 0x35524E54, 1, 0)
    + struct.pack('<dQdqII', 0.05, 200, 0.001234, 1767225600, 0, 0))
# .llm seeds: valid v1 (bytes), v2 (merges, no checksum), v3 (sealed).
import hashlib
# LLM_PARAM_FLOATS = 8192*32 + 4096*32 + 2*8352 + 32 + 8192*32 + 8192
NPAR = 8192*32 + 4096*32 + 2*8352 + 32 + 8192*32 + 8192
params = struct.pack('<%df' % NPAR, *([0.01] * NPAR))
merges = struct.pack('<4H', 97, 98, 99, 100) + struct.pack('<4H', 98, 99, 100, 101)  # a-block then b-block
ti = struct.pack('<dQdq', 0.05, 10, 0.5, 1767225600)
open(os.path.join(d, 'seed-v1.llm'), 'wb').write(
    struct.pack('<III', 0x4C4C4D31, 1, NPAR) + params)
open(os.path.join(d, 'seed-v2.llm'), 'wb').write(
    struct.pack('<IIII', 0x4C4C4D31, 2, NPAR, 4) + params + merges)
hdr3 = struct.pack('<IIII', 0x4C4C4D31, 3, NPAR, 4)
digest = hashlib.sha256(hdr3 + params + merges + ti).digest()
open(os.path.join(d, 'seed.llm'), 'wb').write(
    hdr3 + params + merges + ti + digest)

# command seeds
open(os.path.join(d, 'seed.cmd'), 'w').write(
    "topology 4,6,5,3\ninput 0.1,0.2,0.3,0.4\nslice 1:2\nslice full\n"
    "tau 20\ndt 1\nmod 1.0,1.2\nenergy 100\nmode rate\nfmax 50\nreset\n"
    "topology 1000000,1000000,1000 5\ntopology 2,4,1 rec 2:1\nsave /tmp/x.nn\n")
# hostile command seeds: huge lines, quotes, shell metachars, NULs,
# negative/huge numbers, unterminated tokens
open(os.path.join(d, 'seed.cmd'), 'a').write(
    "input " + ",".join(["1e999"] * 500) + "\n"
    "topology " + "9," * 100 + "1\n"
    "save /tmp/x; touch /tmp/gnuai-pwned\n"
    "load \"/tmp/\\\"quoted\"\n"
    "input -0.0,NaN,inf\n"
    "slice 999999999999999999999:1\n"
    "tau -1\nenergy -100\nmod " + ",".join(["1e30"] * 70) + "\n"
    "input " + "A" * 70000 + "\n"
    "\x00\x01\xff\n")
PYEOF

# --- mutation loop ------------------------------------------------------
FAIL=0
run_driver() { # run_driver <driver> <seed> <tag>
    python3 - "$TMPD" "$ITERS" "$2" "$(pwd)/$1" <<'PYEOF'
import os, random, subprocess, sys
d, iters, seed, driver = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
base = open(seed, 'rb').read()
random.seed(20261130)
bad = 0
for i in range(iters):
    b = bytearray(base)
    for _ in range(random.randint(1, 24)):
        op = random.random()
        pos = random.randrange(len(b))
        if op < 0.6:
            b[pos] = random.randrange(256)
        elif op < 0.8 and len(b) > 8:
            del b[pos:pos + random.randint(1, 16)]
        else:
            b[pos:pos] = bytes(random.randrange(256) for _ in range(random.randint(1, 16)))
    p = os.path.join(d, 'mut.bin')
    open(p, 'wb').write(bytes(b))
    r = subprocess.run([driver, p], capture_output=True, timeout=20, cwd=d)
    if r.returncode < 0 or r.returncode >= 128:
        open(os.path.join(d, 'crash-%d.bin' % i), 'wb').write(bytes(b))
        print('CRASH rc=%d on iteration %d (saved crash-%d.bin)' % (r.returncode, i, i))
        bad += 1
        if bad > 3:
            break
if bad:
    sys.exit(1)
PYEOF
    [ $? -ne 0 ] && { echo "FAIL: $1 crashed (see $TMPD)"; FAIL=1; }
}

run_driver "$NN" "$TMPD/seed.nn" nn
run_driver "$NN" "$TMPD/seed4.nn" nn4
run_driver "$NN" "$TMPD/seed3.nn" nn3
run_driver "$NN" "$TMPD/seed5.nn" nn5
run_driver "$CMD" "$TMPD/seed.cmd" cmd
run_driver "$LLM" "$TMPD/seed.llm" llm3
run_driver "$LLM" "$TMPD/seed-v1.llm" llm1
run_driver "$LLM" "$TMPD/seed-v2.llm" llm2

if [ "$FAIL" = 0 ]; then
    echo "fuzz: OK ($ITERS mutations x 5 drivers, 0 crash)"
    exit 0
fi
exit 1
