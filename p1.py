import matplotlib.pyplot as plt
import math
def sigmoid(x):
    return 1 / (1 + math.exp(-x))
def tanh(x):
    e_pos = math.exp(x)
    e_neg = math.exp(-x)
    return (e_pos - e_neg) / (e_pos + e_neg)
def relu(x):
    if x > 0:
        return x
    else:
        return 0
def leaky_relu(x, alpha=0.01):
    if x > 0:
        return x
    else:
        return alpha * x
x = [i * 0.04 - 10 for i in range(500)]  # from -10 to 10
y_sigmoid = [sigmoid(val) for val in x]
y_tanh = [tanh(val) for val in x]
y_relu = [relu(val) for val in x]
y_leaky_relu = [leaky_relu(val) for val in x]
plt.figure(figsize=(10, 8))
plt.subplot(2, 2, 1)
plt.plot(x, y_sigmoid)
plt.title("Sigmoid")
plt.subplot(2, 2, 2)
plt.plot(x, y_tanh)
plt.title("Tanh")
plt.subplot(2, 2, 3)
plt.plot(x, y_relu)
plt.title("ReLU")
plt.subplot(2, 2, 4)
plt.plot(x, y_leaky_relu)
plt.title("Leaky ReLU")
plt.tight_layout()
plt.show()
