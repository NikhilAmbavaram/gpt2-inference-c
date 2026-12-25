#include <stdio.h>
#include <stdlib.h>
#include "tensor_io.h"

// Reads a tensor file. Returns a malloc'd array (the caller frees it) and fills
// *ndim and shape[0..ndim-1]. On any error, prints what went wrong and returns NULL.
float *read_tensor(const char *path, int *ndim, int shape[4]){
    FILE *t = fopen(path, "rb");
    if (t == NULL){
        perror(path);
        return NULL;
    }
    size_t dims = fread(ndim, sizeof(int), 1, t);
    if (dims < 1){
        fprintf(stderr, "%s: file ended early while reading the shape\n", path);
        fclose(t);
        return NULL;
    }
    if (*ndim < 1 || *ndim > 4){
        fprintf(stderr, "%s: bad ndim %d (must be 1 to 4)\n", path, *ndim);
        fclose(t);
        return NULL;
    }
    size_t s = 1;
    for (int i = 0; i < *ndim; i++){
        size_t dimension = fread(&shape[i], sizeof(int), 1, t);
        if (dimension < 1){
            fprintf(stderr, "%s: file ended early while reading the shape\n", path);
            fclose(t);
            return NULL;
        }
        if (shape[i] < 1){
            fprintf(stderr, "%s: bad size %d in dimension %d\n", path, shape[i], i);
            fclose(t);
            return NULL;
        }
        s *= shape[i];
    }
    float *m = malloc(s * sizeof(*m));
    if (m == NULL){
        fprintf(stderr, "%s: out of memory\n", path);
        fclose(t);
        return NULL;
    }
    size_t got = fread(m, sizeof(float), s, t);
    if (got != s){
        fprintf(stderr, "%s: file ended early while reading the values\n", path);
        free(m);
        fclose(t);
        return NULL;
    }
    fclose(t);
    return m;
}

// Writes data in the format above. Returns 0 on success, -1 on error.
int write_tensor(const char *path, const float *data, int ndim, const int shape[4]){
    if (ndim < 1 || ndim > 4){
        fprintf(stderr, "%s: bad ndim %d (must be 1 to 4)\n", path, ndim);
        return -1;
    }
    for (int i = 0; i < ndim; i++){
        if (shape[i] < 1){
            fprintf(stderr, "%s: bad size %d in dimension %d\n", path, shape[i], i);
            return -1;
        }
    }
    FILE *t = fopen(path, "wb");
    if (t == NULL){
        perror(path);
        return -1;
    }
    size_t ndimw = fwrite(&ndim, sizeof(int), 1, t);
    if (ndimw < 1){
        perror(path);
        fclose(t);
        return -1;
    }
    size_t s = 1;
    for (int i = 0; i < ndim; i++){
        size_t shapew = fwrite(&shape[i], sizeof(int), 1, t);
        if (shapew < 1){
            perror(path);
            fclose(t);
            return -1;
        }
        s *= shape[i];
    }
    size_t written = fwrite(data, sizeof(float), s, t);
    if (written != s){
        perror(path);
        fclose(t);
        return -1;
    }
    if (fclose(t) != 0) {
        perror(path);
        return -1;
    }
    return 0;
}

int load_tensor(const char *path, Tensor *t) {
    t->data = read_tensor(path, &t->ndim, t->shape);
    if (t->data == NULL) {
        return -1;
    }
    return 0;
}

void free_tensor(Tensor *t){
    free(t->data);
    t->data = NULL;
}