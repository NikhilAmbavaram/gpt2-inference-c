#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"
#include "kernels.h"

// Usage: run_layernorm X.bin GAMMA.bin BETA.bin OUT.bin
// Reads x [R, C], gamma [C] and beta [C], runs layer norm on each row
// (eps = 1e-5, GPT-2's value), writes out [R, C].
int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Should be in form 'run_layernorm X.bin GAMMA.bin BETA.bin OUT.bin'\n");
        return 1;
    }

    Tensor x, gamma, beta;
    if (load_tensor(argv[1], &x) != 0) {
        return 1;
    }
    if (load_tensor(argv[2], &gamma) != 0) {
        free_tensor(&x);
        return 1;
    }
    if (load_tensor(argv[3], &beta) != 0) {
        free_tensor(&x);
        free_tensor(&gamma);
        return 1;
    }

    int status = 1;
    float *out = NULL;

    if (x.ndim != 2) {
        fprintf(stderr, "run_layernorm needs a 2D x (got ndim %d)\n", x.ndim);
        goto cleanup;
    }
    int R = x.shape[0];
    int C = x.shape[1];
    if (gamma.ndim != 1 || gamma.shape[0] != C || beta.ndim != 1 || beta.shape[0] != C) {
        fprintf(stderr, "gamma and beta must each be 1D with %d values (x is %dx%d)\n", C, R, C);
        goto cleanup;
    }

    out = malloc((size_t)R * C * sizeof(*out));
    if (out == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }

    layernorm_rows(out, x.data, gamma.data, beta.data, R, C, 1e-5f);

    int out_shape[4] = {R, C};
    if (write_tensor(argv[4], out, 2, out_shape) == 0) {   // prints its own error if it fails
        status = 0;
    }

cleanup:
    free(out);   // free(NULL) does nothing, so this is safe on every path
    free_tensor(&x);
    free_tensor(&gamma);
    free_tensor(&beta);
    return status;
}
