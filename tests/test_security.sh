#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# test_security.sh — advanced hostile-input tests for the .nn / .llm
# loaders and the node command parser.
#
# Contract under test: every hostile input must produce EXACTLY ONE
# line of readable JSON from tests/sec_probe and exit code 0 — never a
# crash (signal), never a hang (timeout), never multi-line output.
#
# Usage: tests/test_security.sh   (run from anywhere; paths relative to
#        the script location)
set -u

cd "$(dirname "$0")"
PROBE=./sec_probe
BIN=../src/sigmoid-neuron-translator

if [ ! -x "$PROBE" ]; then
    echo "test_security: SKIP: $PROBE not built"
    exit 77
fi
command -v python3 >/dev/null 2>&1 || { echo "test_security: SKIP: no python3"; exit 77; }

TMPD=$(mktemp -d /tmp/neuron-sec-XXXXXX)
trap 'rm -rf "$TMPD"' EXIT

FAIL=0
RUNS=0

# run_probe <mode> <file> <tag> [timeout-secs] — one hostile input, one
# JSON answer.  Default timeout 10s; bounded-but-heavy cases (16M sparse
# entries, 4k-token decode) get 60s.
run_probe() {
    RUNS=$((RUNS + 1))
    tmo=${4:-10}
    out=$(timeout "$tmo" "$PROBE" "$1" "$2" 2>/dev/null)
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "test_security: FAIL [$3]: exit code $rc (crash/hang?)"
        FAIL=1
        return
    fi
    lines=$(printf '%s\n' "$out" | wc -l)
    if [ "$lines" -ne 1 ]; then
        echo "test_security: FAIL [$3]: $lines output lines, expected exactly 1"
        FAIL=1
        return
    fi
    if ! printf '%s' "$out" | python3 -c 'import json,sys; json.loads(sys.stdin.read())' 2>/dev/null; then
        echo "test_security: FAIL [$3]: output is not one readable JSON line: $out"
        FAIL=1
        return
    fi
}

# run_cli <tag> <args...> — hostile CLI invocation of the binary.
run_cli() {
    tag=$1; shift
    RUNS=$((RUNS + 1))
    if [ ! -x "$BIN" ]; then
        return   # binary absent: CLI cases skipped, probe cases still run
    fi
    out=$(timeout 10 "$BIN" "$@" 2>/dev/null)
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "test_security: FAIL [$tag]: exit code $rc (crash/hang?)"
        FAIL=1
    fi
}

# ----------------------------------------------------------------------
# Generate the hostile corpus files.
# ----------------------------------------------------------------------
python3 - "$TMPD" <<'PYEOF'
import hashlib, os, struct, sys
d = sys.argv[1]

def w(name, data):
    mode = 'wb' if isinstance(data, (bytes, bytearray)) else 'w'
    with open(os.path.join(d, name), mode) as f:
        f.write(data)

MAGIC = 0x4E455552

def topo_v2(lc, sizes, inp=None, out=None, reset=-65.0):
    sizes = list(sizes) + [0] * (8 - len(sizes))
    last = sizes[lc - 1] if 0 < lc <= 8 else 0
    return (struct.pack('<B', lc) + struct.pack('<8H', *sizes)
            + struct.pack('<HH', inp if inp is not None else sizes[0],
                          out if out is not None else last)
            + struct.pack('<f', reset) + b'\x00' * 7)

def counts(sizes, lc):
    tn = sum(sizes[:lc])
    tw = sum(sizes[i] * sizes[i-1] for i in range(1, lc))
    tb = sum(sizes[1:lc])
    return tn, tw, tb

def offsets(sizes, lc):
    lo, wo, bo = [0], [0], [0]
    for i in range(1, lc):
        lo.append(lo[-1] + sizes[i-1])
    for i in range(1, lc):
        wo.append(wo[-1] + sizes[i] * sizes[i-1])
    for i in range(1, lc):
        bo.append(bo[-1] + sizes[i])
    return lo, wo[1:], bo

def v2(lc, sizes, version=2, voltages=None, weights=None, biases=None,
       fcounts=None, offs=None, extra=b''):
    tn, tw, tb = counts(sizes, lc)
    if fcounts:
        tn, tw, tb = fcounts
    lo, wo, bo = offsets(sizes, lc)
    if offs:
        lo, wo, bo = offs
    data = struct.pack('<IH', MAGIC, version) + topo_v2(lc, sizes)
    data += struct.pack('<QQQ', tn, tw, tb)
    data += struct.pack('<%dQ' % lc, *lo)
    data += struct.pack('<%dQ' % (lc - 1), *wo)
    data += struct.pack('<%dQ' % lc, *bo)
    data += struct.pack('<%df' % tn, *(voltages if voltages is not None else [-65.0]*tn))
    data += struct.pack('<%df' % tw, *(weights if weights is not None else [0.01]*tw))
    data += struct.pack('<%df' % tb, *(biases if biases is not None else [0.0]*tb))
    return data + extra

S4 = [4, 6, 5, 3]
tn, tw, tb = counts(S4, 4)

def v4_extra(tau=20.0, dt=1.0, rec=(-1, -1, 0)):
    return (struct.pack('<%df' % tn, *([0.0]*tn))          # state
            + struct.pack('<%df' % tn, *([0.0]*tn))        # energy
            + struct.pack('<dd', tau, dt)                  # tau, dt
            + struct.pack('<qq', 0, 0)                     # timestamp
            + struct.pack('<8f', *([1.0]*8))               # modulation
            + struct.pack('<d', 0.0)                       # energy_budget
            + struct.pack('<?', 0)                         # rate_mode
            + struct.pack('<d', 100.0)                     # f_max
            + struct.pack('<ii', rec[0], rec[1])           # rec_src/dst
            + struct.pack('<Q', rec[2]))                   # total_rec

# --- valid controls ---------------------------------------------------
w('ok-v2.nn', v2(4, S4))
w('ok-v4.nn', v2(4, S4, version=4, extra=v4_extra()))

# --- hostile v2/v4/v5 .nn files ---------------------------------------
w('empty.nn', b'')
w('onebyte.nn', b'N')
w('badmagic.nn', struct.pack('<IH', 0xDEADBEEF, 2) + topo_v2(4, S4))
for ver in (0, 1, 6, 65535):
    w('badver-%d.nn' % ver, struct.pack('<IH', MAGIC, ver) + topo_v2(4, S4))
for lc in (0, 1, 9, 255):
    w('badlc-%d.nn' % lc, struct.pack('<IH', MAGIC, 2) + topo_v2(lc, [1]*8))
w('zerosize.nn', v2(3, [0, 5, 3]))
# ~4.3e9 weights > NET_MAX_TOTAL_WEIGHTS: the loader rejects it from the
# header alone, so a header-only file suffices (no 17 GB payload needed)
_hh = struct.pack('<IH', MAGIC, 2) + topo_v2(2, [65535, 65535]) \
      + struct.pack('<QQQ', 131070, 65535 * 65535, 65535) \
      + struct.pack('<2Q', 0, 65535) + struct.pack('<1Q', 0) + struct.pack('<2Q', 0, 65535)
w('hugedense.nn', _hh)
w('countmismatch.nn', v2(4, S4, fcounts=(tn, tw + 1, tb)))
lo, wo, bo = offsets(S4, 4)
w('badoffset.nn', v2(4, S4, offs=(lo, wo, [b + 1 for b in bo])))
w('nanweights.nn', v2(4, S4, weights=[float('nan')]*tw))
w('infvoltage.nn', v2(4, S4, voltages=[float('inf')] + [-65.0]*(tn-1)))
w('trailing.nn', v2(4, S4) + b'X')
w('truncated.nn', v2(4, S4)[:-4])
w('random2m.nn', struct.pack('<IH', MAGIC, 2) + os.urandom(2*1024*1024))
# v4 with hostile scalar/rec fields
w('v4-nantau.nn', v2(4, S4, version=4, extra=v4_extra(tau=float('nan'))))
w('v4-badrec.nn', v2(4, S4, version=4, extra=v4_extra(rec=(0, 99, 1))))
w('v4-hugerec.nn', v2(4, S4, version=4, extra=v4_extra(rec=(2, 1, 2**64 - 1))))
# v5 with bad trailer
w('v5-badtrailer.nn', v2(4, S4, version=5, extra=v4_extra() + struct.pack('<IHH', 0xDEADBEEF, 1, 0) + struct.pack('<dQdqII', 0.05, 1, 0.5, 0, 0, 0)))
w('v5-trunc.nn', v2(4, S4, version=5, extra=v4_extra() + b'\x00' * 10))

# --- hostile v3 (sparse) .nn files ------------------------------------
def topo_v3(lc, sizes, inp=None, out=None, reset=-65.0):
    sizes = list(sizes) + [0] * (8 - len(sizes))
    last = sizes[lc - 1] if 0 < lc <= 8 else 0
    return (struct.pack('<B', lc) + struct.pack('<8I', *sizes)
            + struct.pack('<II', inp if inp is not None else sizes[0],
                          out if out is not None else last)
            + struct.pack('<f', reset) + b'\x00' * 11)

def v3(lc, sizes, nnz=0, entries=b'', volts=None, biases=None,
       fcounts=None, offs=None, version=3):
    sizes = list(sizes)
    tn = sum(sizes[:lc]); tw = sum(sizes[i]*sizes[i-1] for i in range(1, lc)); tb = sum(sizes[1:lc])
    if fcounts: tn, tw, tb = fcounts
    lo, wo, bo = [0], [0], [0]
    for i in range(1, lc):
        lo.append(lo[-1] + sizes[i-1])
    for i in range(1, lc):
        wo.append(wo[-1] + sizes[i]*sizes[i-1])
    for i in range(1, lc):
        bo.append(bo[-1] + sizes[i])
    if offs: lo, wo, bo = offs
    data = struct.pack('<IH', MAGIC, version) + topo_v3(lc, sizes)
    data += struct.pack('<QQQQ', tn, tw, tb, nnz)
    data += struct.pack('<%dQ' % lc, *lo)
    data += struct.pack('<%dQ' % (lc-1), *wo[1:])
    data += struct.pack('<%dQ' % lc, *bo)
    data += entries
    data += struct.pack('<%df' % tn, *(volts if volts is not None else [-65.0]*tn))
    data += struct.pack('<%df' % tb, *(biases if biases is not None else [0.0]*tb))
    return data

W3 = [1000, 1000, 100]
nnz_ok = 4
ent_ok = b''.join(struct.pack('<Qf', i * 1000, 0.01) for i in range(nnz_ok))
w('ok-v3.nn', v3(3, W3, nnz=nnz_ok, entries=ent_ok))
w('v3-lc255.nn', struct.pack('<IH', MAGIC, 3) + topo_v3(255, [1]*8))
w('v3-zerosize.nn', v3(3, [0, 5, 3]))
w('v3-hugesize.nn', v3(2, [1000001, 1000001]))
w('v3-hugennz.nn', v3(3, W3, nnz=2**64 - 1, entries=b''))
w('v3-nnzbig.nn', v3(3, W3, nnz=17 * 1024 * 1024, entries=b''))
w('v3-badinput.nn', struct.pack('<IH', MAGIC, 3) + topo_v3(3, W3, inp=999))
# entries: out-of-range index, unsorted, NaN value
tn3 = sum(W3); tw3 = W3[1]*W3[0] + W3[2]*W3[1]
ent_bad_idx = struct.pack('<Qf', tw3 + 5, 0.1)
w('v3-oobidx.nn', v3(3, W3, nnz=1, entries=ent_bad_idx))
ent_unsorted = struct.pack('<Qf', 5000, 0.1) + struct.pack('<Qf', 100, 0.1)
w('v3-unsorted.nn', v3(3, W3, nnz=2, entries=ent_unsorted))
ent_nan = struct.pack('<Qf', 0, float('nan'))
w('v3-nan.nn', v3(3, W3, nnz=1, entries=ent_nan))
w('v3-trailing.nn', v3(3, W3, nnz=nnz_ok, entries=ent_ok) + b'X')
w('v3-truncated.nn', v3(3, W3, nnz=nnz_ok, entries=ent_ok)[:-4])
w('v3-fcount.nn', v3(3, W3, nnz=nnz_ok, entries=ent_ok, fcounts=(tn3 + 1, tw3, sum(W3[1:]))))

# --- hostile .llm files ------------------------------------------------
LMAGIC = 0x4C4C4D31
NPAR = 8192*32 + 4096*32 + 2*8352 + 32 + 8192*32 + 8192
params = struct.pack('<%df' % NPAR, *([0.01]*NPAR))

def llm3(nmerges, a, b, seal=True):
    hdr = struct.pack('<IIII', LMAGIC, 3, NPAR, nmerges)
    payload = params + struct.pack('<%dH' % nmerges, *a) + struct.pack('<%dH' % nmerges, *b)
    ti = struct.pack('<dQdq', 0.05, 10, 0.5, 1767225600)
    digest = hashlib.sha256(hdr + payload + ti).digest() if seal else b'\x00' * 32
    return hdr + payload + ti + digest

# cyclic merge table: merge 0 = (259, 97) -> self-reference (recursion bomb)
w('llm-cyclic.llm', llm3(1, [259], [97]))
# two-node cycle: 259 = (260, 97), 260 = (259, 98)
w('llm-cycle2.llm', llm3(2, [260, 259], [97, 98]))
w('llm-badhash.llm', llm3(1, [97], [98], seal=False))
w('llm-hugemerges.llm', struct.pack('<IIII', LMAGIC, 2, NPAR, 8000) + params + b'\x00' * 16)
w('llm-badmagic.llm', struct.pack('<IIII', 0xDEADBEEF, 3, NPAR, 0) + params)
w('llm-truncated.llm', llm3(1, [97], [98])[:100])
w('llm-garbage.llm', struct.pack('<IIII', LMAGIC, 3, NPAR, 0) + os.urandom(4096))
w('ok-v3.llm', llm3(2, [97, 98], [98, 99]))

# --- hostile command files (raw bytes, NUL allowed) -------------------
def c(name, data):
    w(name, data if isinstance(data, (bytes, bytearray)) else data.encode('utf-8', 'surrogateescape'))

c('cmd-empty', b'')
c('cmd-nul', b'\x00')
c('cmd-nul-mid', b'input 1,2,3\x00garbage')
c('cmd-nul-prefix', b'\x00\x01\xff topology 2,2')
c('cmd-invalid-utf8', b'analyze \xff\xfe\xfd bad \xc3\x28 utf8')
c('cmd-fmt-analyze', b'analyze %s%s%s%s%n%n%n %9999999$d %p%p%p')
c('cmd-fmt-save', b'save %n%n%n%n /tmp/x.nn')
c('cmd-fmt-gen', b'gen %s%s%s%s%n%n prompt %p%p%p%p%p')
c('cmd-shell-meta', b'analyze `; $(touch /tmp/gnuai-sec-pwned) | & && || ; rm -rf /')
c('cmd-shell-save', b'save ' + d.encode() + b'/x; touch /tmp/gnuai-sec-pwned .nn')
c('cmd-shell-load', b'load ../../etc/shadow; cat /etc/passwd | nc 1.2.3.4 80')
c('cmd-traversal-load', b'load ../../../../../../etc/passwd')
c('cmd-abs-load', b'load /etc/shadow')
c('cmd-traversal-bpe', b'bpe ../../../etc/passwd 10')
# NOTE: `train <real corpus>` is intentionally NOT in the timed set: the
# node train command runs a fixed 500 SGD steps over a 256-token window,
# which takes minutes on large corpora while holding the command mutex
# (availability finding F5 in the review — left as designed).
c('cmd-train-traversal', b'train ../../../nonexistent/corpus.txt')
c('cmd-train-missing', b'train /nonexistent/corpus.txt')
c('cmd-train-tiny', b'train ' + d.encode() + b'/tiny.txt')
c('cmd-unterminated', b'analyze "unterminated \\\' quote `tick {brace [bracket')
c('cmd-dup-keys', b'analyze {"a":1,"a":2,"a":3} \'\'\'\'\'')
c('cmd-huge-line', b'input ' + b'1,' * 500000 + b'1')          # ~1 MB
c('cmd-over-limit', b'x' * (1024 * 1024 + 1))                     # > NETWORK_COMMAND_MAX
c('cmd-at-limit', b'input ' + b'1,' * 524287 + b'1')               # ~1 MB exactly-ish
c('cmd-many-values', b'input ' + b','.join([b'1e999'] * 70000))
c('cmd-negatives', b'input -0.0,NaN,inf,-1e999,-')
c('cmd-slice-huge', b'slice 99999999999999999999:1')
c('cmd-slice-neg', b'slice -1:2')
c('cmd-slice-rev', b'slice 3:1')
c('cmd-tau-neg', b'tau -1')
c('cmd-tau-inf', b'tau 1e999')
c('cmd-tau-nan', b'tau nan')
c('cmd-energy-neg', b'energy -100')
c('cmd-mod-huge', b'mod ' + b','.join([b'1e300'] * 70))
c('cmd-mod-nan', b'mod nan,nan')
c('cmd-traininfo-neg', b'traininfo -1 -1 -1')
c('cmd-traininfo-huge', b'traininfo 1e300 99999999999999999999 1e300')
c('cmd-topology-9layers', b'topology ' + b','.join([b'9'] * 9))
c('cmd-topology-zeros', b'topology 0,0')
c('cmd-topology-neg', b'topology -5,3,1')
c('cmd-topology-huge', b'topology 65536,65536,65536')
c('cmd-sparse-huge', b'topology-sparse 1000000,1000000,1000 99999999999999999999')
c('cmd-sparse-nnzneg', b'topology-sparse 1000000,1000000,1000 -1')
c('cmd-sparse-max', b'topology-sparse 1000000,1000000,1000 16777216')
c('cmd-rec-bad', b'topology 2,4,1 rec 99:98')
c('cmd-rec-huge', b'topology 30000,30000,1 rec 30000:30000')
c('cmd-genx-huge', b'genx -1 4294967295 -1 4294967295 4294967295 hello world')
c('cmd-genx-nan', b'genx nan nan nan nan nan prompt')
c('cmd-step-posmax', b'llm step 4294967295 token 8191')
c('cmd-step-tokmax', b'llm step 0 token 65535')
c('cmd-step-vec-short', b'llm step 0 vec 1,2,3')
c('cmd-step-vec-nan', b'llm step 0 vec ' + b','.join([b'nan'] * 32))
c('cmd-tok2text-many', b'llm tok2text ' + b','.join([b'65535'] * 255))
c('cmd-tok2text-neg', b'llm tok2text -1,-2,18446744073709551615')
c('cmd-sample-huge', b'llm sample 1e999 4294967295 1e999 4294967295')
c('cmd-analyze-long', b'analyze ' + b'A' * 100000 + b' error line 999999999999999999999')
c('cmd-analyze-error-long', b'analyze ' + b'x' * 100 + b'error')
c('cmd-load-symlink', b'load ' + d.encode() + b'/link.nn')
c('cmd-bpe-big', b'bpe ' + d.encode() + b'/bigcorpus.txt 7933')
c('cmd-llm-save', b'llm save ' + d.encode() + b'/out.llm')
c('cmd-llm-load-cyclic', b'llm load ' + d.encode() + b'/llm-cyclic.llm')
c('cmd-llm-tok2text-after-cyclic', b'llm tok2text 259,260,261')
c('cmd-newline', b'input 1,2,3\ninput 4,5,6')
c('cmd-cr', b'reset\r')
c('cmd-tabs', b'\t\tinput\t1,2,3,4\t\t')
c('cmd-only-spaces', b'   ')
c('cmd-analyze-empty', b'analyze ')
c('cmd-unknown', b'frobnicate the network please')

# big corpus for the bpe DoS case (200 KB) and a tiny train corpus
w('bigcorpus.txt', (b'the quick brown fox jumps over the lazy dog. ' * 5000))
w('tiny.txt', b'hi')
# symlink target for load-symlink
try:
    os.symlink('/etc/passwd', os.path.join(d, 'link.nn'))
except OSError:
    pass
PYEOF
if [ $? -ne 0 ]; then
    echo "test_security: FAIL: could not generate the hostile corpus"
    exit 1
fi

# ----------------------------------------------------------------------
# Run every generated .nn / .llm file through the probe.
# ----------------------------------------------------------------------
for f in "$TMPD"/*.nn; do
    run_probe nn "$f" "nn:$(basename "$f")"
done
for f in "$TMPD"/*.llm; do
    run_probe llm "$f" "llm:$(basename "$f")"
done

# ----------------------------------------------------------------------
# Run every hostile command file.
# ----------------------------------------------------------------------
for f in "$TMPD"/cmd-*; do
    tag="cmd:$(basename "$f")"
    case "$tag" in
        cmd:cmd-sparse-max|cmd:cmd-genx-huge) run_probe cmd "$f" "$tag" 60 ;;
        *) run_probe cmd "$f" "$tag" ;;
    esac
done

# ----------------------------------------------------------------------
# CLI regression: --steps must be clamped (used to hang forever).
# ----------------------------------------------------------------------
printf 'hi' > "$TMPD/tiny.txt"
run_cli "cli:steps-negative" --gen hi --train "$TMPD/tiny.txt" --steps -1 --tokens 2
run_cli "cli:steps-huge" --gen hi --train "$TMPD/tiny.txt" --steps 99999999999999999999 --tokens 2
run_cli "cli:tokens-negative" --gen hi --tokens -5
run_cli "cli:temp-nan" --gen hi --temp nan --tokens 2

# ----------------------------------------------------------------------
if [ -e /tmp/gnuai-sec-pwned ]; then
    echo "test_security: FAIL: shell metacharacters were executed (/tmp/gnuai-sec-pwned exists)"
    FAIL=1
fi

if [ "$FAIL" = 0 ]; then
    echo "test_security: OK ($RUNS hostile inputs, 0 crash, 0 hang, 0 invalid output)"
    exit 0
fi
echo "test_security: FAILED"
exit 1
