import numpy as np

def save(path, values):
    a = np.asarray(values, dtype=np.float32)                     # 1
    with open(path, "wb") as f:                                  # 2
        np.array([a.ndim, *a.shape], dtype=np.int32).tofile(f)   # 3
        a.tofile(f)                                              # 4

save("data/tiny.bin",    [[1, 2, 3], [4, 5, 6]])
save("data/case1_A.bin", [[1, 2, 3], [4, 5, 6]])
save("data/case1_B.bin", [[7, 8], [9, 10], [11, 12]])

# Deliberately broken files
with open("data/badndim.bin", "wb") as f:
    np.array([7, 2, 3], dtype=np.int32).tofile(f)    # header only, claims ndim = 7
with open("data/zerosize.bin", "wb") as f:
    np.array([2, 0, 3], dtype=np.int32).tofile(f)    # a size of 0