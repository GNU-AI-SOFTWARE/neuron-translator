# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

if ON_HURD
translatordir = /hurd
translator_PROGRAMS = sigmoid-neuron-translator
else
bin_PROGRAMS = sigmoid-neuron-translator
endif

# --- The compute core -------------------------------------------------
# neuron.c is pure C23/POSIX (feedforward sigmoid network,
# contiguous memory, no allocation in the hot paths) ;
# trivfs-hooks.c implements the trivfs_S_* functions called by
# the libtrivfs demuxer.  These two files are linked in all
# cases ; only the main loop changes (see configure.ac).
CORE_SOURCES = \
    neuron.c \
    llm.c \
    llm-backend.c \
    llm-cmd.c \
    analyze.c \
    sha256.c \
    commands.c \
    trivfs-hooks.c

AM_CPPFLAGS = -I$(top_srcdir)/include

# --- Backend CUDA (si configure --with-cuda) --------------------------
if HAVE_CUDA
CUDA_SOURCES = llm-cuda.cu
AM_CPPFLAGS += -DHAVE_CUDA
LIBS += $(CUDA_LIBS)
endif

if HAVE_HIP
HIP_SOURCES = llm-hip.cpp
AM_CPPFLAGS += -DHAVE_HIP
LIBS += $(HIP_LIBS)
endif

# --- Backend SYCL / oneAPI (si configure --with-sycl) -----------------
if HAVE_SYCL
SYCL_SOURCES = llm-sycl.sycl
AM_CPPFLAGS += -DHAVE_SYCL
LIBS += $(SYCL_LIBS)
# the SYCL runtime requires the DPC++ linker driver (-fsycl at link)
sigmoid_neuron_translator_LINK = $(SYCLCXX) $(SYCL_FLAGS) $(AM_CXXFLAGS) $(CXXFLAGS) $(AM_LDFLAGS) $(LDFLAGS) -o $@
else
sigmoid_neuron_translator_LINK = $(LINK)
endif

SUFFIXES = .cu .sycl
.cu.o:
	$(NVCC) $(DEFS) $(DEFAULT_INCLUDES) $(AM_CPPFLAGS) $(CPPFLAGS) \
	    -DHAVE_CUDA -O2 -c -o $@ $<
.sycl.o:
	$(SYCLCXX) $(DEFS) $(DEFAULT_INCLUDES) $(AM_CPPFLAGS) $(CPPFLAGS) \
	    $(SYCL_FLAGS) -x c++ -fPIE -O2 -c -o $@ $<
AM_CFLAGS = $(C23_CFLAGS) -D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L \
            -DDEBUG -Wall -Wextra

# --- The main loop, depending on the system --------------------------
# On GNU/Hurd, main-hurd.c follows the canonical structure of a
# trivfs translator (trivfs_startup then server loop) ; elsewhere,
# main.c builds the same binary in verification mode.
if ON_HURD
sigmoid_neuron_translator_SOURCES = $(CORE_SOURCES) $(CUDA_SOURCES) $(HIP_SOURCES) $(SYCL_SOURCES) main-hurd.c
sigmoid_neuron_translator_CPPFLAGS = $(AM_CPPFLAGS) -DON_HURD
sigmoid_neuron_translator_LDADD = -ltrivfs -lfshelp -lports \
                                 -lshouldbeinlibc -lm -lpthread
else
sigmoid_neuron_translator_SOURCES = $(CORE_SOURCES) $(CUDA_SOURCES) $(HIP_SOURCES) $(SYCL_SOURCES) main.c
sigmoid_neuron_translator_CPPFLAGS = $(AM_CPPFLAGS)
sigmoid_neuron_translator_LDADD = -lm -lpthread
endif
