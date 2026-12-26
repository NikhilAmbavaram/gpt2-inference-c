#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"
#include "kernels.h"

// Usage: run_gelu X.bin OUT.bin
// Reads x (any shape), applies GELU to every value, writes out with the same shape.
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Should be in form 'run_gelu X.bin OUT.bin'\n");
        return 1;
    }

    Tensor x;
    if (load_tensor(argv[1], &x) != 0) {
        return 1;
    }

    // GELU works on each number by itself, so the shape doesn't matter:
    // just count how many numbers there are.
    size_t count = 1;
    for (int i = 0; i < x.ndim; i++) {
        count *= (size_t)x.shape[i];
    }

    float *out = malloc(count * sizeof(*out));
    if (out == NULL) {
        fprintf(stderr, "out of memory\n");
        free_tensor(&x);
        return 1;
    }

    gelu(out, x.data, (int)count);

    int status = write_tensor(argv[2], out, x.ndim, x.shape);   // prints its own error if it fails

    free_tensor(&x);
    free(out);
    return status == 0 ? 0 : 1;
}
