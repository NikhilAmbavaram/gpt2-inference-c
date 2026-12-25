#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernels.h"

// Comparator for qsort
int compare(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}


double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}


void fill_random(float *a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        a[i] = rand() / (float)RAND_MAX - 0.5f;
    }
}

int main(void) {
    srand(42);
    int M = 64, K = 768, N = 2304;
    float *A    = malloc((size_t)M * K * sizeof *A);
    float *B    = malloc((size_t)K * N * sizeof *B);
    float *out1 = malloc((size_t)M * N * sizeof *out1);
    float *out2 = malloc((size_t)M * N * sizeof *out2);
    if (A == NULL || B == NULL || out1 == NULL || out2 == NULL) {
        fprintf(stderr, "out of memory\n");
        free(A); free(B); free(out1); free(out2);   // free(NULL) is harmless
        return 1;
    }
    fill_random(A, (size_t)M * K);
    fill_random(B, (size_t)K * N);


    matmul(out1, A, B, NULL, M, K, N);
    matmul_ikj(out2, A, B, NULL, M, K, N);

    double sa[5];
    double sb[5]; 
    for (int i = 0; i < 5; i++) {
        double start = now_seconds();
        matmul(out1, A, B, NULL, M, K, N);
        sa[i] = now_seconds() - start;

        start = now_seconds();
        matmul_ikj(out2, A, B, NULL, M, K, N);
        sb[i] = now_seconds() - start;
    }

    qsort(sa, 5, sizeof(double), compare);
    qsort(sb, 5, sizeof(double), compare);
    double flops = 2.0 * M * K * N;
    double gflopa = flops / sa[2] / 1e9;
    double gflopb = flops / sb[2] / 1e9;

    float maxdiff = 0.0f;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        float d = fabsf(out1[i] - out2[i]);
        if (d > maxdiff) {
            maxdiff = d;
        }
    }

    printf("ijk  %dx%d @ %dx%d   median %8.2f ms   %6.2f GFLOP/s\n", M, K, K, N, sa[2] * 1e3, gflopa);
    printf("ikj  %dx%d @ %dx%d   median %8.2f ms   %6.2f GFLOP/s\n", M, K, K, N, sb[2] * 1e3, gflopb);
    printf("max |ijk - ikj| = %g\n", maxdiff);

    free(A);
    free(B);
    free(out1);
    free(out2);
    return 0;
}