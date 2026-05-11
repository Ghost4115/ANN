X = []
Y = []
for i in range(10):
    ascii_val = ord(str(i))
    feature = ascii_val % 2   # 0 for even, 1 for odd
    X.append(feature)
    if i % 2 == 0:
        Y.append(1)   # Even
    else:
        Y.append(0)   # Odd
w = 0.0
b = 0.0
lr = 0.1
def activation(x):
    if x >= 0:
        return 1
    else:
        return 0
for epoch in range(10):
    for i in range(len(X)):
        net = w * X[i] + b
        y_pred = activation(net)
        error = Y[i] - y_pred
        w = w + lr * error * X[i]
        b = b + lr * error

print("Testing Perceptron:\n")
for i in range(10):
    feature = ord(str(i)) % 2
    result = activation(w * feature + b)
    if result == 1:
        print(i, "is EVEN")
    else:
        print(i, "is ODD")
