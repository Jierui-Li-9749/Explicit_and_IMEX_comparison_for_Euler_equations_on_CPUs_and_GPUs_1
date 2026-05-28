AMREX_HOME ?= ../../external/amrex

DIM = 1
COMP = gnu
PRECISION = DOUBLE
DEBUG = FALSE
USE_ASSERTION = TRUE
USE_MPI    = TRUE
USE_OMP    = FALSE
USE_CUDA   = FALSE
USE_HIP    = FALSE
EBASE = main

include ./Make.package
include ../../Source/Make.package

VPATH_LOCATIONS  += ../../Source
INCLUDE_LOCATIONS += ../../Source

include $(AMREX_HOME)/Src/Base/Make.package
include $(AMREX_HOME)/Src/Boundary/Make.package
include $(AMREX_HOME)/Src/AmrCore/Make.package
include $(AMREX_HOME)/Src/Amr/Make.package

include $(AMREX_HOME)/Tools/GNUMake/Make.defs
include $(AMREX_HOME)/Tools/GNUMake/Make.rules
