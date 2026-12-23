//Read and write the project's tensor file format.

import numpy as np


def save(path, array):
    """Write `array` to `path` as float32 in the tensor format."""
    a = np.asarray(array, dtype=np.float32)
    if not 1 <= a.ndim <= 4:
        raise ValueError(f"{path}: ndim must be 1 to 4, got {a.ndim}")
    with open(path, "wb") as f:
        np.array([a.ndim, *a.shape], dtype=np.int32).tofile(f)
        np.ascontiguousarray(a).tofile(f)


def load(path):
    """Read a tensor file and return a float32 array with its shape."""
    with open(path, "rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=1)
        if header.size != 1:
            raise ValueError(f"{path}: file ended early while reading ndim")
        ndim = int(header[0])
        if not 1 <= ndim <= 4:
            raise ValueError(f"{path}: bad ndim {ndim} (must be 1 to 4)")
        shape = np.fromfile(f, dtype=np.int32, count=ndim)
        if shape.size != ndim or (shape < 1).any():
            raise ValueError(f"{path}: bad or missing shape {shape.tolist()}")
        count = int(np.prod(shape))
        values = np.fromfile(f, dtype=np.float32, count=count)
        if values.size != count:
            raise ValueError(f"{path}: expected {count} values, found {values.size}")
        return values.reshape(tuple(int(s) for s in shape))
