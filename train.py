import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# 1. Load dataset
print("Downloading/Loading MNIST dataset (this might take a minute)...")
# fetch_openml downloads the original 784-dimensional MNIST images
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='auto')

# 2. Data preprocessing
print("Preprocessing data...")
# Normalize pixel values (0–255 -> 0-1)
X = X / 255.0

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# 3. Build model (Scikit-learn MLP Classifier)
print("Building model (MLP Classifier)...")
model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=15, alpha=1e-4,
                      solver='adam', verbose=10, random_state=1,
                      learning_rate_init=0.01)

# 4. Train model
print("Training model...")
model.fit(X_train, y_train)

# 5. Evaluation
print("Evaluating model...")
predictions = model.predict(X_test)
test_acc = accuracy_score(y_test, predictions)
print(f"\nTest accuracy: {test_acc:.4f}")

# Save the trained model
print("Saving model to 'mnist_model.pkl'...")
joblib.dump(model, "mnist_model.pkl")

# 6. Visualization
print("Visualizing some predictions...")
plt.figure(figsize=(10, 2))
for i in range(5):
    plt.subplot(1, 5, i+1)
    # Reshape back to 28x28 for displaying
    plt.imshow(X_test[i].reshape(28, 28), cmap='gray')
    pred_label = predictions[i]
    actual_label = y_test[i]
    plt.title(f"P: {pred_label} | A: {actual_label}")
    plt.axis('off')
plt.tight_layout()
plt.savefig("sample_predictions.png")
print("Visualizations saved as 'sample_predictions.png'.")
