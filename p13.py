# =========================================================
# MNIST Digit Recognition using
# TensorFlow + Keras + PyTorch
# =========================================================

import tensorflow as tf
from tensorflow import keras
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =========================================================
# PART 1: TensorFlow CNN
# =========================================================
print("\n=== TensorFlow ===")

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

X_train = X_train.reshape(-1,28,28,1) / 255.0
X_test  = X_test.reshape(-1,28,28,1) / 255.0

tf_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28,28,1)),   
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(10)
])

tf_model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

tf_model.fit(X_train, y_train, epochs=3, verbose=0)

_, tf_acc = tf_model.evaluate(X_test, y_test, verbose=0)
print("TensorFlow Accuracy:", round(tf_acc, 4))

# PART 2: Keras CNN
print("\n=== Keras ===")

keras_model = keras.Sequential([
    keras.layers.Input(shape=(28,28,1)),  
    keras.layers.Conv2D(32, (3,3), activation='relu'),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),
    keras.layers.Dense(10, activation='softmax')
])

keras_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

keras_model.fit(X_train, y_train, epochs=3, verbose=0)

_, keras_acc = keras_model.evaluate(X_test, y_test, verbose=0)
print("Keras Accuracy:", round(keras_acc, 4))


# PART 3: PyTorch CNN
print("\n=== PyTorch ===")
transform = transforms.ToTensor()
train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data  = datasets.MNIST('./data', train=False, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 32, 3)
        self.pool = nn.MaxPool2d(2,2)
        self.fc   = nn.Linear(32*13*13, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(-1, 32*13*13)
        return self.fc(x)
model = CNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Training
for epoch in range(3):
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
# Testing
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        _, pred = torch.max(model(images), 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()

print("PyTorch Accuracy:", round(correct/total, 4))
