#ifndef TENSOR_IO_H
#define TENSOR_IO_H

typedef struct {
    float *data;   // malloc'd values, row-major
    int ndim;      // number of dimensions
    int shape[4];  // size of each dimension
} Tensor;

// Reads a tensor file. Returns a malloc'd array (the caller frees it) and fills
// *ndim and shape[0..ndim-1]. On any error, prints what went wrong and returns NULL.
float *read_tensor(const char *path, int *ndim, int shape[4]);

// Writes data in the format above. Returns 0 on success, -1 on error.
int write_tensor(const char *path, const float *data, int ndim, const int shape[4]);

// Loads a tensor file into t. Returns 0 on success, -1 on error.
// The caller owns t->data and must call free_tensor(t).
int load_tensor(const char *path, Tensor *t);

// Frees t->data and sets it to NULL.
void free_tensor(Tensor *t);

#endif