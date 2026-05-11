import numpy as np

# -------------------------------
# STEP 1: XOR Dataset
# -------------------------------
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

# -------------------------------
# STEP 2: Activation Functions
# -------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def dsigmoid(a):
    return a * (1 - a)

# -------------------------------
# STEP 3: Initialize Weights
# -------------------------------
np.random.seed(42)

W1 = np.random.rand(2, 2)   # Input → Hidden
b1 = np.random.rand(1, 2)

W2 = np.random.rand(2, 1)   # Hidden → Output
b2 = np.random.rand(1, 1)

lr = 0.5

# -------------------------------
# STEP 4: Training (Backpropagation)
# -------------------------------
for epoch in range(10000):

    # Forward Pass
    h = sigmoid(np.dot(X, W1) + b1)
    o = sigmoid(np.dot(h, W2) + b2)

    # Error
    error = y - o

    # Backpropagation
    d_output = error * dsigmoid(o)
    d_hidden = d_output.dot(W2.T) * dsigmoid(h)

    # Update weights
    W2 += h.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr

    W1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

# -------------------------------
# STEP 5: Display Results
# -------------------------------
print("XOR Training Results:\n")

for i in range(len(X)):
    h = sigmoid(np.dot(X[i], W1) + b1)
    o = sigmoid(np.dot(h, W2) + b2)
    print(f"{X[i]} -> {int(round(o[0][0]))}")

# -------------------------------
# STEP 6: User Input Testing
# -------------------------------
a = int(input("\nEnter first input (0 or 1): "))
b = int(input("Enter second input (0 or 1): "))

inp = np.array([[a, b]])

h = sigmoid(np.dot(inp, W1) + b1)
o = sigmoid(np.dot(h, W2) + b2)

print("Predicted XOR Output:", int(round(o[0][0])))
