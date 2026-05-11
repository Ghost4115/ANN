import tensorflow as tf
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# STEP 1: Load Dataset
data = load_breast_cancer()
X, y = data.data, data.target

# STEP 2: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# STEP 3: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# PART 1: Neural Network (Feed-Forward + Backpropagation)
print("\n=== Neural Network Model ===")

nn_model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

nn_model.compile(optimizer='adam',
                 loss='binary_crossentropy',
                 metrics=['accuracy'])

nn_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)

nn_loss, nn_acc = nn_model.evaluate(X_test, y_test, verbose=0)
print("Accuracy:", round(nn_acc, 4))

# PART 2: Logistic Regression (TensorFlow)
print("\n=== Logistic Regression Model ===")

log_model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation='sigmoid', input_shape=(X_train.shape[1],))
])

log_model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

log_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)

log_loss, log_acc = log_model.evaluate(X_test, y_test, verbose=0)
print("Accuracy:", round(log_acc, 4))

# Evaluation
y_pred = (log_model.predict(X_test) > 0.5).astype(int)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
