#ifndef KERNELS_H
#define KERNELS_H

// out[M,N] = A[M,K] @ B[K,N] + bias[N]. If bias is NULL, no bias is added.
void matmul(float *out, const float *A, const float *B, const float *bias, int M, int K, int N);

void matmul_ikj(float *out, const float *A, const float *B, const float *bias, int M, int K, int N);

#endif