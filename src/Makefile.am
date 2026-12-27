# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

if ON_HURD
translatordir = /hurd
translator_PROGRAMS = sigmoid-neuron-translator
else
bin_PROGRAMS = sigmoid-neuron-translator
endif

# --- Le cœur de calcul ------------------------------------------------
# neuron.c est du C23/POSIX pur (réseau sigmoïde feedforward,
# mémoire contiguë, aucune allocation dans les chemins chauds) ;
# trivfs-hooks.c implémente les fonctions trivfs_S_* appelées par
# le demuxer de libtrivfs.  Ces deux fichiers sont liés dans tous
# les cas ; seule la boucle principale change (voir configure.ac).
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

# --- La boucle principale, selon le système ---------------------------
# Sur GNU/Hurd, main-hurd.c suit la structure canonique d'un
# translator trivfs (trivfs_startup puis boucle serveur) ; ailleurs,
# main.c construit le même binaire en mode vérification.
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
