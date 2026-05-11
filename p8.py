import numpy as np
# Match Function
def match(x, w):
    return np.sum(np.logical_and(x, w)) / np.sum(x)

# Training Function
def art_train(X, vigilance=0.7):
    weights = []
    
    for x in X:
        x = np.array(x)
        found = False
        
        for i in range(len(weights)):
            if match(x, weights[i]) >= vigilance:
                weights[i] = np.logical_and(weights[i], x).astype(int)
                found = True
                break
        
        if not found:
            weights.append(x.copy())
    
    return weights
# Prediction Function
def predict(x, weights, vigilance=0.7):
    x = np.array(x)
    
    for i, w in enumerate(weights):
        if match(x, w) >= vigilance:
            return i
    
    return -1   # No matching cluster

# Input Patterns
X = [
    [1, 1, 0, 0],
    [1, 1, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 0]
]

# Training
weights = art_train(X)

print("Learned Patterns:")
for i, w in enumerate(weights):
    print(f"Cluster {i}: {w}")

# Testing
test_pattern = [0, 0, 0, 1]
cluster = predict(test_pattern, weights)

print("\nTest Pattern:", test_pattern)
print("Belongs to Cluster:", cluster)
