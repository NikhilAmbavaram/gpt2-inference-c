#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"

int main(int argc, char **argv) {
    if (argc != 2){
        fprintf(stderr, "Should be in form 'print_tensor FILE'\n");
        return 1;
    }
    int ndim;
    int shape[4];
    float *data = read_tensor(argv[1], &ndim, shape);
    if (data == NULL){
        return 1;
    }
    printf("ndim %d, ", ndim);
    printf("shape [%d", shape[0]);
    size_t s = shape[0];
    for (int i = 1; i < ndim; i++){
        printf(", %d", shape[i]);
        s *= shape[i];
    }
    printf("], %zu values\n", s);
    if (s >= 10){
        printf("First values: ");
        for (int i = 0; i < 10; i++){
            printf("%f ", data[i]);
        }
    }
    else{
        printf("First values: ");
        for (size_t i = 0; i < s; i++){
            printf("%f ", data[i]);
        }
    }
    printf("\n");
    free(data);
    return 0;
}