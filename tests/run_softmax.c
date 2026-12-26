#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"
#include "kernels.h"

// Usage: run_softmax X.bin OUT.bin
// Reads a 2D tensor x [R, C], runs softmax on each row, writes out [R, C].
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Should be in form 'run_softmax X.bin OUT.bin'\n");
        return 1;
    }

    Tensor x;
    if (load_tensor(argv[1], &x) != 0) {
        return 1;
    }
    if (x.ndim != 2) {
        fprintf(stderr, "run_softmax needs a 2D input (got ndim %d)\n", x.ndim);
        free_tensor(&x);
        return 1;
    }

    int R = x.shape[0];
    int C = x.shape[1];
    float *out = malloc((size_t)R * C * sizeof(*out));
    if (out == NULL) {
        fprintf(stderr, "out of memory\n");
        free_tensor(&x);
        return 1;
    }

    softmax_rows(out, x.data, R, C);

    int out_shape[4] = {R, C};
    int status = write_tensor(argv[2], out, 2, out_shape);   // prints its own error if it fails

    free_tensor(&x);
    free(out);
    return status == 0 ? 0 : 1;
}
