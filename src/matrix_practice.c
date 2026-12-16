/**
 * @file matrix_practice.c
 * @brief practice for matrix fundamentals
 */

#include <stdio.h>
#include <stdlib.h>

float *make_matrix(int R, int C);                             // malloc R*C floats, NULL-checked
void fill_pattern(float *m, int R, int C);                  // element (i, j) = i*10 + j
void print_matrix(const float *m, int R, int C);            // one row per line, each value %5.1f
void transpose(float *out, const float *in, int R, int C);  // in is R x C, out is C x R
void get_column(float *out, const float *m, int R, int C, int j);  // out gets R floats

int main(void) {
    float *mat = make_matrix(3, 5);
    fill_pattern(mat, 3, 5);
    print_matrix(mat, 3, 5);
    float *mat2 = make_matrix(5, 3);
    transpose(mat2, mat, 3, 5);
    print_matrix(mat2, 5, 3);
    float col[3];
    get_column(col, mat, 3, 5, 3);
    for (int i = 0; i < 3; i++) {
        printf("%f ", col[i]);
    }
    printf("\n");
    free(mat);
    mat = NULL;
    free(mat2);
    mat2 = NULL;
    return EXIT_SUCCESS;
}

float *make_matrix(int R, int C){
    float *m = malloc(R * C * sizeof(*m));
    if (m == NULL){
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return m;
}

void fill_pattern(float *m, int R, int C){
    for (int i = 0; i < R; i++){
        for (int j = 0; j < C; j++){
            m[i*C+j] = i*10+j;
        }
    }
}

void print_matrix(const float *m, int R, int C){
    for (int i = 0; i < R; i++){
        for (int j = 0; j < C; j++){
            printf("%5.1f ", m[i*C+j]);
        }
        printf("\n");
    }
}

void transpose(float *out, const float *in, int R, int C){
    for (int j = 0; j < C; j++){
        for (int i = 0; i < R; i++){
            out[j*R + i] = in[i*C + j];
        }
    }
}

void get_column(float *out, const float *m, int R, int C, int j){
    for (int i = 0; i < R; i++){
        out[i] = m[i*C+j];
    }
}