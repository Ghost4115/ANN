import numpy as np
# STEP 1: Define Digit Patterns (5x3 → 15 inputs)
digits = {
    0: [1,1,1, 1,0,1, 1,0,1, 1,0,1, 1,1,1],
    1: [0,1,0, 1,1,0, 0,1,0, 0,1,0, 1,1,1],
    2: [1,1,1, 0,0,1, 1,1,1, 1,0,0, 1,1,1],
    3: [1,1,1, 0,0,1, 1,1,1, 0,0,1, 1,1,1],
    9: [1,1,1, 1,0,1, 1,1,1, 0,0,1, 1,1,1]
}

labels = [0, 1, 2, 3, 9]

# Convert to numpy arrays
X = np.array([digits[d] for d in labels])
y = np.arange(len(labels))   # class indices (0–4)



# STEP 2: Initialize Weights
W = np.zeros((len(labels), 15))   # 5 neurons × 15 inputs
b = np.zeros(len(labels))
lr = 0.1

# STEP 3: Prediction Function
def predict(x):
    scores = np.dot(W, x) + b
    return np.argmax(scores)
# STEP 4: Training (Perceptron Rule)
for epoch in range(50):
    for xi, yi in zip(X, y):
        y_pred = predict(xi)
        
        if y_pred != yi:
            W[yi] += lr * xi
            b[yi] += lr
            W[y_pred] -= lr * xi
            b[y_pred] -= lr
# STEP 5: Testing on Training Data
print("Digit Recognition Results:\n")
for i, xi in enumerate(X):
    pred = predict(xi)
    print(f"Actual: {labels[i]}  ->  Predicted: {labels[pred]}")
# STEP 6: Test with New Input
test = np.array([
    1,1,1,
    0,0,1,
    1,1,1,
    0,0,1,
    1,1,1
])   # Digit 3

pred = predict(test)

print("\nTest Pattern Recognized as Digit:", labels[pred])

