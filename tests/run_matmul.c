#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"
#include "kernels.h"

int main(int argc, char **argv) {
    if (argc != 4){
        fprintf(stderr, "Should be in form 'run_matmul A.bin B.bin OUT.bin'\n");
        return 1;
    }
    int ndimA;
    int shapeA[4];
    float *A = read_tensor(argv[1], &ndimA, shapeA);
    if (A == NULL){
        return 1;
    }
    int ndimB;
    int shapeB[4];
    float *B = read_tensor(argv[2], &ndimB, shapeB);
    if (B == NULL){
        free(A);
        return 1;
    }
    if (ndimA != 2 || ndimB != 2){
        fprintf(stderr, "run_matmul needs 2D inputs\n");
        free(A);
        free(B);
        return 1;
    }
    if (shapeA[1] != shapeB[0]){
        fprintf(stderr, "Inner sizes don't match\n");
        free(A);
        free(B);
        return 1;
    }
    int M = shapeA[0];
    int K = shapeA[1];
    int N = shapeB[1];
    float *r = malloc(M * N * sizeof(*r));
    if (r == NULL){
        fprintf(stderr, "out of memory\n");
        free (A);
        free (B);
        return 1;
    }
    matmul(r, A, B, NULL, M, K, N);
    int out_shape[4] = {M, N};
    if (write_tensor(argv[3], r, 2, out_shape) != 0){
        free (A);
        free (B);
        free (r);
        return 1;
    }
    free (A);
    free (B);
    free (r);
    return 0;
}