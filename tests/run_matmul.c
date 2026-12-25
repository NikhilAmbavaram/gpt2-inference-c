#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"
#include "kernels.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "Should be in form 'run_matmul A.bin B.bin OUT.bin'\n");
        return 1;
    }

    Tensor A, B;
    if (load_tensor(argv[1], &A) != 0) {
        return 1;
    }
    if (load_tensor(argv[2], &B) != 0) {
        free_tensor(&A);
        return 1;
    }
    if (A.ndim != 2 || B.ndim != 2) {
        fprintf(stderr, "run_matmul needs 2D inputs (got ndim %d and %d)\n", A.ndim, B.ndim);
        free_tensor(&A);
        free_tensor(&B);
        return 1;
    }
    if (A.shape[1] != B.shape[0]) {
        fprintf(stderr, "Inner sizes don't match: A is %dx%d, B is %dx%d\n",
                A.shape[0], A.shape[1], B.shape[0], B.shape[1]);
        free_tensor(&A);
        free_tensor(&B);
        return 1;
    }

    int M = A.shape[0];
    int K = A.shape[1];
    int N = B.shape[1];
    float *r = malloc((size_t)M * N * sizeof(*r));
    if (r == NULL) {
        fprintf(stderr, "out of memory\n");
        free_tensor(&A);
        free_tensor(&B);
        return 1;
    }

    matmul(r, A.data, B.data, NULL, M, K, N);

    int out_shape[4] = {M, N};
    int status = write_tensor(argv[3], r, 2, out_shape);

    free_tensor(&A);
    free_tensor(&B);
    free(r);
    return status == 0 ? 0 : 1;
}