# ----------------------------------------------------------------------------
# gpt2-inference-c Makefile
#
#   make          build everything (normal builds)
#   make debug    build everything with AddressSanitizer + UBSan
#   make bench    build everything with -O3 -march=native
#   make test     build and run every tests/test_*.c program (debug builds)
#   make clean    delete build/


CC          = gcc
CFLAGS      = -std=c11 -Wall -Wextra -O2 -g
DEBUG_FLAGS = -std=c11 -Wall -Wextra -O0 -g -fsanitize=address,undefined
BENCH_FLAGS = -std=c11 -Wall -Wextra -O3 -march=native
LDLIBS      = -lm
INC         = -Isrc

# Library code shared by every test program (only the files that exist yet).
LIB_SRCS = $(wildcard src/kernels.c src/tensor_io.c)
LIB_HDRS = $(wildcard src/*.h)

# Standalone practice programs in src/, each with its own main().
PRACTICE = $(basename $(notdir $(wildcard src/hello.c src/arrays.c src/matrix_practice.c)))

# Every tests/*.c file is a program that uses the library.
TESTS = $(basename $(notdir $(wildcard tests/*.c)))

# The ones `make test` runs.
SMALL_TESTS = $(filter test_%,$(TESTS))

PROGRAMS = $(addprefix build/,$(PRACTICE) $(TESTS))

all:   $(PROGRAMS)
debug: $(addsuffix _debug,$(PROGRAMS))
bench: $(addsuffix _bench,$(PROGRAMS))

test: $(addsuffix _debug,$(addprefix build/,$(SMALL_TESTS)))
	@for t in $(SMALL_TESTS); do echo "== $$t"; ./build/$${t}_debug || exit 1; done
	@echo "All tests passed."

clean:
	rm -rf build

.PHONY: all debug bench test clean

build:
	mkdir -p build

# Practice programs: src/NAME.c -> build/NAME, build/NAME_debug, build/NAME_bench
build/%_debug: src/%.c | build
	$(CC) $(DEBUG_FLAGS) $< -o $@ $(LDLIBS)
build/%_bench: src/%.c | build
	$(CC) $(BENCH_FLAGS) $< -o $@ $(LDLIBS)
build/%: src/%.c | build
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

# Test programs: tests/NAME.c + library -> build/NAME, build/NAME_debug, build/NAME_bench
build/%_debug: tests/%.c $(LIB_SRCS) $(LIB_HDRS) | build
	$(CC) $(DEBUG_FLAGS) $(INC) $< $(LIB_SRCS) -o $@ $(LDLIBS)
build/%_bench: tests/%.c $(LIB_SRCS) $(LIB_HDRS) | build
	$(CC) $(BENCH_FLAGS) $(INC) $< $(LIB_SRCS) -o $@ $(LDLIBS)
build/%: tests/%.c $(LIB_SRCS) $(LIB_HDRS) | build
	$(CC) $(CFLAGS) $(INC) $< $(LIB_SRCS) -o $@ $(LDLIBS)