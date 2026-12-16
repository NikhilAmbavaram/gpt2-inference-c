CC      = gcc
CFLAGS  = -std=c11 -Wall -Wextra -O2 -g
DEBUG_FLAGS = -std=c11 -Wall -Wextra -O0 -g -fsanitize=address,undefined
BENCH_FLAGS = -std=c11 -Wall -Wextra -O3 -march=native
LDLIBS  = -lm

build/hello: src/hello.c
	mkdir -p build
	$(CC) $(CFLAGS) src/hello.c -o build/hello $(LDLIBS)
build/hello_debug: src/hello.c
	mkdir -p build
	$(CC) $(DEBUG_FLAGS) src/hello.c -o build/hello_debug $(LDLIBS)
build/hello_bench: src/hello.c
	mkdir -p build
	$(CC) $(BENCH_FLAGS) src/hello.c -o build/hello_bench $(LDLIBS)

debug: build/hello_debug
bench: build/hello_bench

clean:
	rm -rf build

.PHONY: debug bench clean
