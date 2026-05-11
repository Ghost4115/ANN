import numpy as np
def sign(x):
    return np.where(x >= 0, 1, -1)
patterns = np.array([
    [1, -1, 1, -1],
    [1, 1, -1, -1],
    [-1, 1, -1, 1],
    [-1, -1, 1, 1]
])
n = patterns.shape[1]
W = np.zeros((n, n))
for p in patterns:
    W += np.outer(p, p)
np.fill_diagonal(W, 0)
print("Weight Matrix:\n", W)
x = np.array([1, -1, 1, -1])
for _ in range(10):
    x = sign(np.dot(x, W))
print("\nRecalled Pattern:", x)

