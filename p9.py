import numpy as np
sigmoid = lambda x: 1 / (1 + np.exp(-x))
sigmoid_deriv = lambda x: x * (1 - x)
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])
np.random.seed(1)
wh = np.random.rand(2,2)
bh = np.random.rand(1,2)
wo = np.random.rand(2,1)
bo = np.random.rand(1,1)
lr = 0.5
for _ in range(10000):
    h = sigmoid(np.dot(X, wh) + bh)
    o = sigmoid(np.dot(h, wo) + bo)
    d_o = (y - o) * sigmoid_deriv(o)
    d_h = d_o.dot(wo.T) * sigmoid_deriv(h)
    wo += h.T.dot(d_o) * lr
    bo += np.sum(d_o, axis=0)
    wh += X.T.dot(d_h) * lr
    bh += np.sum(d_h, axis=0)
a = float(input("Enter first input (0 or 1): "))
b = float(input("Enter second input (0 or 1): "))
user_input = np.array([[a, b]])
hidden = sigmoid(np.dot(user_input, wh) + bh)
output = sigmoid(np.dot(hidden, wo) + bo)
print(f"Predicted output: {int(round(output[0][0]))}")

