import matplotlib.pyplot as plt
X = [[1,1], [2,1], [2,2], [3,2],   # Class 0
     [4,4], [5,4], [5,5], [6,5]]   # Class 1
Y = [0,0,0,0, 1,1,1,1]
w1 = 0
w2 = 0
b = 0
lr = 0.1
def step(net):
    if net >= 0:
        return 1
    else:
        return 0
for epoch in range(20):
    for i in range(len(X)):
        x1 = X[i][0]
        x2 = X[i][1]
        net = w1*x1 + w2*x2 + b
        y_pred = step(net)
        error = Y[i] - y_pred
        w1 = w1 + lr * error * x1
        w2 = w2 + lr * error * x2
        b = b + lr * error
for i in range(len(X)):
    if Y[i] == 1:
        plt.scatter(X[i][0], X[i][1], marker='o')
    else:
        plt.scatter(X[i][0], X[i][1], marker='x')
x_vals = [0, 7]
y_vals = []
for x in x_vals:
    if w2 != 0:
        y = (-w1*x - b) / w2
    else:
        y = 0
    y_vals.append(y)
plt.plot(x_vals, y_vals)
plt.xlabel("X1")
plt.ylabel("X2")
plt.title("Perceptron Decision Region")
plt.show()
print("Final Weights:", w1, w2)
print("Final Bias:", b)
