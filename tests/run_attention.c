#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"
#include "kernels.h"

// Usage: run_attention QKV.bin OUT.bin [N_HEAD]
// Reads qkv [T, 3C], runs causal multi-head attention, writes out [T, C].
// N_HEAD defaults to 12 (GPT-2 small).
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "Should be in form 'run_attention QKV.bin OUT.bin [N_HEAD]'\n");
        return 1;
    }
    int n_head = (argc == 4) ? atoi(argv[3]) : 12;
    if (n_head < 1) {
        fprintf(stderr, "N_HEAD must be a whole number of at least 1 (got '%s')\n", argv[3]);
        return 1;
    }

    Tensor qkv;
    if (load_tensor(argv[1], &qkv) != 0) {
        return 1;
    }
    if (qkv.ndim != 2 || qkv.shape[1] % 3 != 0) {
        fprintf(stderr, "run_attention needs a 2D qkv whose width is a multiple of 3\n");
        free_tensor(&qkv);
        return 1;
    }

    int T = qkv.shape[0];
    int C = qkv.shape[1] / 3;
    if (C % n_head != 0) {
        fprintf(stderr, "C = %d doesn't split evenly into %d heads\n", C, n_head);
        free_tensor(&qkv);
        return 1;
    }

    float *out = malloc((size_t)T * C * sizeof(*out));
    if (out == NULL) {
        fprintf(stderr, "out of memory\n");
        free_tensor(&qkv);
        return 1;
    }

    attention(out, qkv.data, T, C, n_head);

    int out_shape[4] = {T, C};
    int status = write_tensor(argv[2], out, 2, out_shape);   // prints its own error if it fails

    free_tensor(&qkv);
    free(out);
    return status == 0 ? 0 : 1;
}
