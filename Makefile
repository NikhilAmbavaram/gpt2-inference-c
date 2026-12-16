CC      = gcc
CFLAGS  = -std=c11 -Wall -Wextra -O2 -g
DEBUG_FLAGS = -std=c11 -Wall -Wextra -O0 -g -fsanitize=address,undefined
BENCH_FLAGS = -std=c11 -Wall -Wextra -O3 -march=native
LDLIBS  = -lm

all: build/hello build/arrays

build/hello: src/hello.c
	mkdir -p build
	$(CC) $(CFLAGS) src/hello.c -o build/hello $(LDLIBS)
build/hello_debug: src/hello.c
	mkdir -p build
	$(CC) $(DEBUG_FLAGS) src/hello.c -o build/hello_debug $(LDLIBS)
build/hello_bench: src/hello.c
	mkdir -p build
	$(CC) $(BENCH_FLAGS) src/hello.c -o build/hello_bench $(LDLIBS)

build/arrays: src/arrays.c
	mkdir -p build
	$(CC) $(CFLAGS) src/arrays.c -o build/arrays $(LDLIBS)
build/arrays_debug: src/arrays.c
	mkdir -p build
	$(CC) $(DEBUG_FLAGS) src/arrays.c -o build/arrays_debug $(LDLIBS)
build/arrays_bench: src/arrays.c
	mkdir -p build
	$(CC) $(BENCH_FLAGS) src/arrays.c -o build/arrays_bench $(LDLIBS)

debug: build/arrays_debug build/hello_debug
bench: build/arrays_bench build/hello_bench

clean:
	rm -rf build

.PHONY: debug bench clean all
