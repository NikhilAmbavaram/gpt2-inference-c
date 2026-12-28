#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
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

void matmul_ikj(float *out, const float *A, const float *B, const float *bias, int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        float *row = &out[i*N];
        for (int j = 0; j < N; j++) {
            row[j] = (bias == NULL) ? 0.0f : bias[j];
        }
        for (int k = 0; k < K; k++) {
            float a = A[i*K + k];
            const float *brow = &B[k*N];
            for (int j = 0; j < N; j++) {
                row[j] += a * brow[j];
            }
        }
    }
}

// Softmax of each row of x [R, C], written to out [R, C]. out may be the same array as x.
void softmax_rows(float *out, const float *x, int R, int C){
    for (int i = 0; i < R; i++){
        float max = x[i*C];
        float total = 0;
        for (int j = 1; j < C; j++){
            if (x[i*C + j] > max){
                max = x[i*C + j];
            }
        }
        for (int j = 0; j < C; j++){
            out[i*C+j] = expf(x[i*C+j] - max);
            total += out[i*C+j];
        }
        for (int j = 0; j < C; j++){
            out[i*C+j] = out[i*C+j]/total;
        }
    }
}

// Layer norm of each row of x [R, C]. gamma and beta have C values. out may equal x.
void layernorm_rows(float *out, const float *x, const float *gamma, const float *beta, int R, int C, float eps){
    for (int i = 0; i < R; i++){
        float mean = 0;
        for (int j = 0; j < C; j++){
            mean += x[i*C+j];
        }
        mean = mean/C;
        float var = 0;
        for (int j = 0; j < C; j++){
            var += (x[i*C+j] - mean)*(x[i*C+j] - mean);
        }
        var = var/C;
        float inv_std = 1/sqrtf(var + eps);
        for (int j = 0; j<C; j++){
            out[i*C+j] = (x[i*C+j] - mean)*inv_std*gamma[j]+beta[j];
        }
    }
}

void gelu(float *out, const float *x, int n){
    float c = 0.7978845608f;
    for (int i = 0; i < n; i++){
        float v = x[i];
        out[i] = 0.5f*v*(1.0f + tanhf(c*(v + 0.044715f*v*v*v)));
    }
}

// Causal attention for one head. q, k, v and out are each [T, hs], row-major.
void attention_head(float *out, const float *q, const float *k, const float *v, int T, int hs){
    float scale = 1/sqrtf(hs);
    float *scores = malloc(T*sizeof(*scores));
    if (scores == NULL){
        fprintf(stderr, "Ran out of space\n");
        return;
    }
    for (int i = 0; i < T; i++){
        for (int j = 0; j <= i; j++){
            float dot = 0;
            for (int d = 0; d < hs; d++){
                dot += q[i*hs+d] * k[j*hs+d];
            }
            scores[j] = dot*scale;
        }

        softmax_rows(scores, scores, 1, i+1);

        for (int d = 0; d < hs; d++){
            float sum = 0;
            for (int j = 0; j <= i; j++){
                sum += scores[j] * v[j*hs+d];
            }
            out[i*hs+d] = sum;
        }
    }
    free(scores);
}

// Causal multi-head attention. qkv is [T, 3C]; each row is laid out [ q | k | v ].
// out is [T, C]. hs = C / n_head; head h uses columns h*hs to h*hs + hs - 1 of q, k and v.
void attention(float *out, const float *qkv, int T, int C, int n_head){
    int hs = C/n_head;
    float scale = 1/sqrtf(hs);
    float *scores = malloc(T*sizeof(*scores));
    if (scores == NULL){
        fprintf(stderr, "Ran out of space");
        return;
    }

    for (int h = 0; h < n_head; h++){
        for (int i = 0; i < T; i++){
            const float *qi = qkv + i*3*C + h*hs;
            float *oi = out + i*C + h*hs;

            for (int j = 0; j <=i; j++){
                const float *kj = qkv + j*3*C + C + h*hs;
                float dot = 0;
                for (int d = 0; d < hs; d++){
                    dot += qi[d] * kj[d];
                }
                scores[j] = dot * scale;
            }

            softmax_rows(scores, scores, 1, i+1);

            for (int d = 0; d < hs; d++){
                float sum = 0;
                for (int j = 0; j <= i; j++){
                    const float *vj = qkv + j*3*C + 2*C + h*hs;
                    sum += scores[j]*vj[d];
                }
                oi[d] = sum;
            }
        }
    }

    free(scores);
}