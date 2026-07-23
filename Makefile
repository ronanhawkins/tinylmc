CC = gcc
SRCS = $(shell find src -name '*.c')
DEBUG_FLAGS = -g -Wall -Wextra -fsanitize=address
RELEASE_FLAGS = -O3 -march=native -funroll-loops -Wall -Wextra

# OpenMP: Apple clang has no built-in support, use Homebrew libomp
# (brew install libomp). falls back to a serial build if not found.
LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
ifneq ($(LIBOMP_PREFIX),)
OMP_FLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
OMP_LIBS  = -L$(LIBOMP_PREFIX)/lib -lomp
else
OMP_FLAGS = -Wno-source-uses-openmp
OMP_LIBS  =
endif

.PHONY: debug release clean

debug:
	$(CC) $(DEBUG_FLAGS) $(OMP_FLAGS) $(SRCS) -o slm_debug -lm $(OMP_LIBS)

release:
	$(CC) $(RELEASE_FLAGS) $(OMP_FLAGS) $(SRCS) -o slm -lm $(OMP_LIBS)

clean:
	rm -rf slm slm_debug *.dSYM
