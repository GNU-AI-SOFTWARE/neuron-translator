# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Claire Marie Coralie Énée <claire@gnu-ai.org>

AC_INIT([sigmoid-neuron-translator], m4_esyscmd([cat VERSION | tr -d ' 
']), [claire@gnu-ai.org])
AC_CONFIG_SRCDIR([src/neuron.c])
AM_INIT_AUTOMAKE([-Wall -Werror foreign subdir-objects])

AC_CANONICAL_HOST

# System extensions (POSIX/XSI): defines _GNU_SOURCE etc. in config.h.
# Required by the POSIX.1-2008 interfaces of the compute core.  This
# macro must run before anything that compiles.
AC_USE_SYSTEM_EXTENSIONS

AC_PROG_CC
AC_PROG_CXX
AM_PROG_AR
AC_PROG_RANLIB

# Le projet est écrit en C23 ; certains compilateurs nomment encore ce
# mode « c2x ».  Exiger l'un des deux (même politique que
# httpfs-translator, pour une pile homogène).
AC_CACHE_CHECK([whether the C compiler accepts C23], [snt_cv_c23], [
  snt_cv_c23=no
  for snt_flag in -std=c23 -std=c2x; do
    snt_save_CFLAGS=$CFLAGS
    CFLAGS="$CFLAGS $snt_flag"
    AC_COMPILE_IFELSE(
      [AC_LANG_PROGRAM([[
        constexpr int snt_c23_test = 1;
        static void *snt_c23_p = nullptr;]],
        [[return snt_c23_p == nullptr ? snt_c23_test : 0;]])],
      [snt_cv_c23=$snt_flag])
    CFLAGS=$snt_save_CFLAGS
    test "x$snt_cv_c23" != xno && break
  done])
AS_IF([test "x$snt_cv_c23" = xno],
      [AC_MSG_ERROR([a C23 compiler is required (GCC 13 or newer)])])
AC_SUBST([C23_CFLAGS], [$snt_cv_c23])

AC_CONFIG_HEADERS([config.h])

# --- GNU/Hurd ou non ---------------------------------------------------
# Le cœur de calcul (neuron.c) est du C23/POSIX pur et se compile
# partout ; seules la boucle serveur trivfs et l'édition de liens
# des bibliothèques Hurd sont propres à GNU/Hurd.  Le système
# hôte décide quelle boucle principale est liée :
#   - gnu*/mach*  : main-hurd.c (trivfs_startup + boucle serveur) ;
#   - sinon       : main.c (binaire de vérification, imprimant la
#                   bannière d'aide — utile pour `make check` et
#                   la compilation continue sur les autres POSIX).
case "$host_os" in
  gnu*|mach*) hurd_system=yes ;;
  *)          hurd_system=no ;;
esac
AM_CONDITIONAL([ON_HURD], [test "x$hurd_system" = xyes])

# --- Support CUDA (optionnel) ------------------------------------------
# --with-cuda : compile le backend GPU (src/llm-cuda.cu via nvcc) pour le
# forward pass du LLM. Sans l'option, le binaire reste 100 % CPU.
AC_ARG_WITH([cuda],
  [AS_HELP_STRING([--with-cuda], [build the CUDA GPU backend for the LLM forward pass (needs nvcc)])],
  [with_cuda=$withval], [with_cuda=no])
have_cuda=no
AS_IF([test "x$with_cuda" = xyes],
  [AC_CHECK_PROGS([NVCC], [nvcc], [none])
   AS_IF([test "x$NVCC" != xnone],
     [have_cuda=yes
      AC_DEFINE([HAVE_CUDA], [1], [CUDA backend compiled in])
      AC_SUBST([NVCC])
      AC_SUBST([CUDA_LIBS], ["-lcudart -lcuda"])],
     [AC_MSG_ERROR([--with-cuda given but nvcc not found])])])
AM_CONDITIONAL([HAVE_CUDA], [test "x$have_cuda" = xyes])

# --- Support HIP / ROCm (AMD, optionnel) -------------------------------
# --with-hip : backend GPU AMD via hipcc (ROCm).  Indépendant de CUDA.
AC_ARG_WITH([hip],
  [AS_HELP_STRING([--with-hip], [build the HIP/ROCm (AMD) GPU backend for the LLM forward pass (needs hipcc)])],
  [with_hip=$withval], [with_hip=no])
have_hip=no
AS_IF([test "x$with_hip" = xyes],
  [AC_CHECK_PROGS([HIPCC], [hipcc], [none])
   AS_IF([test "x$HIPCC" != xnone],
     [have_hip=yes
      AC_DEFINE([HAVE_HIP], [1], [HIP/ROCm backend compiled in])
      AC_SUBST([HIPCC])
      CXX="$HIPCC"   # the .cpp backend is compiled by hipcc (built-in rule)
      AC_SUBST([HIP_LIBS], ["-lamdhip64"])],
     [AC_MSG_ERROR([--with-hip given but hipcc not found])])])
AM_CONDITIONAL([HAVE_HIP], [test "x$have_hip" = xyes])

# --- Support SYCL / Intel oneAPI DPC++ (optionnel) ----------------------
# --with-sycl : backend via icpx -fsycl (src/llm-sycl.sycl).  SYCL is
# portable across Intel GPUs (Level Zero) and, via OpenCL, other vendors.
AC_ARG_WITH([sycl],
  [AS_HELP_STRING([--with-sycl], [build the SYCL/oneAPI (Intel DPC++) GPU backend for the LLM forward pass (needs icpx)])],
  [with_sycl=$withval], [with_sycl=no])
have_sycl=no
AS_IF([test "x$with_sycl" = xyes],
  [AC_PATH_PROGS([SYCLCXX], [icpx icx dpcpp], [none])
   AS_IF([test "x$SYCLCXX" != xnone],
     [have_sycl=yes
      AC_DEFINE([HAVE_SYCL], [1], [SYCL/oneAPI backend compiled in])
      AC_SUBST([SYCLCXX])
      AC_SUBST([SYCL_FLAGS], ["-fsycl"])
      dnl oneAPI runtime libs (libsycl, libOpenCL) live next to the compiler
      sycl_libdir=`AS_DIRNAME([$SYCLCXX])`/../lib
      sycl_libdir=`cd "$sycl_libdir" 2>/dev/null && pwd`
      AS_IF([test -n "$sycl_libdir" && test -d "$sycl_libdir"],
        [AC_SUBST([SYCL_LIBS], ["-L$sycl_libdir -Wl,-rpath,$sycl_libdir -lsycl -lOpenCL"])],
        [AC_SUBST([SYCL_LIBS], ["-lsycl -lOpenCL"])])],
     [AC_MSG_ERROR([--with-sycl given but no SYCL compiler (icpx/icx/dpcpp) found])])])
AM_CONDITIONAL([HAVE_SYCL], [test "x$have_sycl" = xyes])

AC_CONFIG_FILES([
    Makefile
    src/Makefile
    tests/Makefile
])
AC_OUTPUT
