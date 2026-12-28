# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

# The CLI conformance test needs nothing but the built binary; the
# model tests exercise the compute core (neuron.c) directly — pure
# POSIX C23, no Hurd libraries, so both suites run on any system.

AM_CPPFLAGS = -I$(top_srcdir)/include
AM_CFLAGS = $(C23_CFLAGS) -D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L \
            -Wall -Wextra

# Mirror the backend defines of src/ so test_backend exercises the
# compiled-in backends (not only the CPU-only refusal path).
if HAVE_CUDA
AM_CPPFLAGS += -DHAVE_CUDA
endif
if HAVE_HIP
AM_CPPFLAGS += -DHAVE_HIP
endif
if HAVE_SYCL
AM_CPPFLAGS += -DHAVE_SYCL
BACKEND_LDADD = $(top_builddir)/src/llm-sycl.o $(SYCL_LIBS) -lstdc++
# link test programs with the DPC++ driver so the SYCL runtime
# device-image registration is linked in
test_backend_LINK = $(SYCLCXX) $(SYCL_FLAGS) $(AM_CXXFLAGS) $(CXXFLAGS) $(AM_LDFLAGS) $(LDFLAGS) -o $@
else
BACKEND_LDADD =
test_backend_LINK = $(LINK)
endif

# fuzz_nn/fuzz_cmd are fuzz.sh drivers (they need a file argument),
# not standalone tests — keep them in check_PROGRAMS but out of TESTS
TESTS = test_cli.sh fuzz.sh test_security.sh test_model test_regressions test_slice test_llm test_backend

EXTRA_DIST = test_cli.sh fuzz.sh test_security.sh

check_PROGRAMS = test_model test_regressions test_slice fuzz_nn fuzz_cmd fuzz_llm \
                 sec_probe test_llm test_backend

# neuron.c is the whole compute core; the test drives it directly,
# the way an external trainer would drive the .nn contract.
# commands.c routes the gen/train/llm node commands to llm-cmd.c, which
# in turn calls the llm.c core: link all of them together.
test_model_SOURCES = test_model.c $(top_srcdir)/src/neuron.c \
                    $(top_srcdir)/src/commands.c \
                    $(top_srcdir)/src/llm.c $(top_srcdir)/src/llm-cmd.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c $(top_srcdir)/src/analyze.c
test_model_LDADD = -lm $(BACKEND_LDADD)
test_regressions_SOURCES = test_regressions.c $(top_srcdir)/src/neuron.c \
                          $(top_srcdir)/src/commands.c \
                          $(top_srcdir)/src/llm.c \
                          $(top_srcdir)/src/llm-cmd.c \
                          $(top_srcdir)/src/sha256.c \
                          $(top_srcdir)/src/llm-backend.c \
                          $(top_srcdir)/src/analyze.c
test_regressions_LDADD = -lm $(BACKEND_LDADD)
test_slice_SOURCES = test_slice.c $(top_srcdir)/src/neuron.c \
                     $(top_srcdir)/src/commands.c \
                     $(top_srcdir)/src/llm.c $(top_srcdir)/src/llm-cmd.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c $(top_srcdir)/src/analyze.c
test_slice_LDADD = -lm $(BACKEND_LDADD)

fuzz_nn_SOURCES = fuzz_nn.c $(top_srcdir)/src/neuron.c \
                   $(top_srcdir)/src/commands.c \
                   $(top_srcdir)/src/llm.c $(top_srcdir)/src/llm-cmd.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c $(top_srcdir)/src/analyze.c
fuzz_nn_LDADD = -lm $(BACKEND_LDADD)
fuzz_llm_SOURCES = fuzz_llm.c $(top_srcdir)/src/llm.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c
fuzz_llm_LDADD = -lm $(BACKEND_LDADD)
fuzz_cmd_SOURCES = fuzz_cmd.c $(top_srcdir)/src/neuron.c \
                   $(top_srcdir)/src/commands.c \
                   $(top_srcdir)/src/llm.c $(top_srcdir)/src/llm-cmd.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c $(top_srcdir)/src/analyze.c
fuzz_cmd_LDADD = -lm $(BACKEND_LDADD)

# sec_probe is the test_security.sh driver: one hostile input per run,
# exactly one JSON answer line, exit 0 unless it crashes.
sec_probe_SOURCES = sec_probe.c $(top_srcdir)/src/neuron.c \
                    $(top_srcdir)/src/commands.c \
                    $(top_srcdir)/src/llm.c $(top_srcdir)/src/llm-cmd.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c $(top_srcdir)/src/analyze.c
sec_probe_LDADD = -lm $(BACKEND_LDADD)

# The generative LLM core (llm.c) is pure C23/POSIX + libm as well.
test_llm_SOURCES = test_llm.c $(top_srcdir)/src/llm.c $(top_srcdir)/src/sha256.c $(top_srcdir)/src/llm-backend.c
test_llm_LDADD = -lm $(BACKEND_LDADD)

test_backend_SOURCES = test_backend.c $(top_srcdir)/src/llm-backend.c
test_backend_LDADD = -lm $(BACKEND_LDADD)
