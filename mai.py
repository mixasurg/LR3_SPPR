import numpy as np
RI_TABLE = {1:0.0,2:0.0,3:0.58,4:0.90,5:1.12,6:1.24,7:1.32,8:1.41,9:1.45,10:1.49}

def enforce_reciprocal(A: np.ndarray) -> np.ndarray:
    A = np.array(A, dtype=float)
    n = A.shape[0]
    A[A <= 0] = 1.0
    np.fill_diagonal(A, 1.0)
    for i in range(n):
        for j in range(i+1, n):
            A[j, i] = 1.0 / (A[i, j] if A[i, j] != 0 else 1.0)
    return A

def priority_vector_geomean(A: np.ndarray) -> np.ndarray:
    A = enforce_reciprocal(A)
    g = np.prod(A, axis=1) ** (1.0 / A.shape[1])
    return g / g.sum()

def consistency_ratio(A: np.ndarray, w: np.ndarray):
    n = A.shape[0]
    Aw = A @ w
    lambda_max = float(np.mean(Aw / w))
    CI = (lambda_max - n) / (n - 1) if n > 2 else 0.0
    RI = RI_TABLE.get(n, 1.49)
    CR = CI / RI if RI > 0 else 0.0
    return CI, CR, lambda_max