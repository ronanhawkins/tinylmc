CC = gcc
SRCS = $(shell find src -name '*.c')
DEBUG_FLAGS = -g -Wall -Wextra -fsanitize=address
RELEASE_FLAGS = -O3 -march=native -funroll-loops -Wall -Wextra

.PHONY: debug release clean

debug:
	$(CC) $(DEBUG_FLAGS) $(SRCS) -o slm_debug -lm

release:
	$(CC) $(RELEASE_FLAGS) $(SRCS) -o slm -lm

clean:
	rm -rf slm slm_debug *.dSYM
