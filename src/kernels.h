#ifndef KERNELS_H
#define KERNELS_H

// out[M,N] = A[M,K] @ B[K,N] + bias[N]. If bias is NULL, no bias is added.
void matmul(float *out, const float *A, const float *B, const float *bias, int M, int K, int N);

void matmul_ikj(float *out, const float *A, const float *B, const float *bias, int M, int K, int N);

// Softmax of each row of x [R, C], written to out [R, C]. out may be the same array as x.
void softmax_rows(float *out, const float *x, int R, int C);

// Layer norm of each row of x [R, C]. gamma and beta have C values. out may equal x.
void layernorm_rows(float *out, const float *x, const float *gamma, const float *beta,
                    int R, int C, float eps);

// GELU (tanh form, as GPT-2 uses) of each of the n values in x, written to out. out may equal x.
void gelu(float *out, const float *x, int n);

// Causal attention for one head. q, k, v and out are each [T, hs], row-major.
void attention_head(float *out, const float *q, const float *k, const float *v, int T, int hs);

// Causal multi-head attention. qkv is [T, 3C]; each row is laid out [ q | k | v ].
// out is [T, C]. hs = C / n_head; head h uses columns h*hs to h*hs + hs - 1 of q, k and v.
void attention(float *out, const float *qkv, int T, int C, int n_head);

#endif
