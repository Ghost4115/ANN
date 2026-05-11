X1 = [1, -1, 1]
Y1 = [1, 1]

X2 = [-1, 1, -1]
Y2 = [-1, -1]

W = [[0, 0],
     [0, 0],
     [0, 0]]

for i in range(3):
    for j in range(2):
        W[i][j] = X1[i]*Y1[j] + X2[i]*Y2[j]

def sign(x):
    if x >= 0:
        return 1
    else:
        return -1

print("Forward Recall:")
for X in [X1, X2]:
    Y_out = []
    for j in range(2):
        s = 0
        for i in range(3):
            s += X[i] * W[i][j]
        Y_out.append(sign(s))
    print("Input:", X, "Output:", Y_out)

print("\nBackward Recall:")
for Y in [Y1, Y2]:
    X_out = []
    for i in range(3):
        s = 0
        for j in range(2):
            s += Y[j] * W[i][j]
        X_out.append(sign(s))
    print("Input:", Y, "Output:", X_out)
