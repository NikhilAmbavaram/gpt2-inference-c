#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    float a[6] = {1, 2, 3, 4, 5, 6};
    float b[6] = {7, 8, 9, 10, 11, 12};
    float c[4];
    float d[4];
    float z[1];
    matmul(c, a, b, NULL, 2, 3, 2);
    for (int i = 0; i < 4; i++) {
        printf("%f ", c[i]);
    }
    printf("\n");
    float bias[2] = {0.5f, -1};
    matmul(d, a, b, bias, 2, 3, 2);
    for (int i = 0; i < 4; i++) {
        printf("%f ", d[i]);
    }
    printf("\n");
    float x[1] = {2};
    float y[1] = {3};
    matmul(z, x, y, NULL, 1, 1, 1);
    for (int i = 0; i < 1; i++) {
        printf("%f ", z[i]);
    }
    printf("\n");
    float e[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    float f[15];
    for (int i = 0; i < 5; i++){
        for (int j = 0; j < 3; j++){
            f[i*3+j] = i+j;
        }
    }
    float g[6];
    matmul(g, e, f, NULL, 2, 5, 3);
    for (int i = 0; i < 6; i++) {
        printf("%f ", g[i]);
    }
    printf("\n");
    return EXIT_SUCCESS;
}