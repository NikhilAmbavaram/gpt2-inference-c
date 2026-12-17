#include <stddef.h>
#include "kernels.h"

void matmul(float *out, const float *A, const float *B, const float *bias, int M, int K, int N) {
    for (int i = 0; i < M; i++){
        for (int j = 0; j < N; j++){
            if (bias == NULL) {
                out[i*N + j] = 0.0f;
            } else {
                out[i*N + j] = bias[j];
            }
            for (int k = 0; k < K; k++){
                out[i*N+j] += A[i*K+k] * B[k*N+j];
            }
        }
    }
}