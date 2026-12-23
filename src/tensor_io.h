// Reads a tensor file. Returns a malloc'd array (the caller frees it) and fills
// *ndim and shape[0..ndim-1]. On any error, prints what went wrong and returns NULL.
float *read_tensor(const char *path, int *ndim, int shape[4]);

// Writes data in the format above. Returns 0 on success, -1 on error.
int write_tensor(const char *path, const float *data, int ndim, const int shape[4]);