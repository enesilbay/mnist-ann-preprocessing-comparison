"""MNIST digit classification with ANN feature experiments.

The script compares two input representations for the same ANN architecture:
raw normalized pixels and OpenCV edge-based preprocessing.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


NUM_TRAIN = 60000
NUM_TEST = 10000
NUM_VAL = 10000
EPOCHS = 10
BATCH_SIZE = 32
MODEL_DIR = Path("models")


def show_preprocessing_stages(img):
    stages = {"Original": img}

    eq = cv2.equalizeHist(img)
    stages["Histogram Equalization"] = eq

    blur = cv2.GaussianBlur(eq, (5, 5), 0)
    stages["Gaussian Blur"] = blur

    edges = cv2.Canny(blur, 50, 150)
    stages["Canny Edges"] = edges

    fig, axes = plt.subplots(2, 2, figsize=(6, 6))
    axes = axes.flat

    for ax, (title, image) in zip(axes, stages.items()):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    plt.suptitle("MNIST Image Processing Stages")
    plt.tight_layout()
    plt.show()


def preprocess_raw(img):
    return img.flatten() / 255.0


def preprocess_edges(img):
    img_eq = cv2.equalizeHist(img)
    img_blur = cv2.GaussianBlur(img_eq, (5, 5), 0)
    img_edges = cv2.Canny(img_blur, 50, 150)

    return img_edges.flatten() / 255.0


def build_model():
    model = Sequential(
        [
            Dense(256, activation="relu", input_shape=(784,)),
            Dropout(0.3),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(64, activation="relu"),
            Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def prepare_data(x_train, y_train, x_test, y_test, preprocess_fn):
    X_train_full = np.array([preprocess_fn(img) for img in x_train[:NUM_TRAIN]])
    y_train_full = y_train[:NUM_TRAIN]

    X_val = X_train_full[-NUM_VAL:]
    y_val = y_train_full[-NUM_VAL:]
    X_train = X_train_full[:-NUM_VAL]
    y_train_sub = y_train_full[:-NUM_VAL]

    X_test = np.array([preprocess_fn(img) for img in x_test[:NUM_TEST]])
    y_test_sub = y_test[:NUM_TEST]

    return X_train, y_train_sub, X_val, y_val, X_test, y_test_sub


def plot_training_history(history, title):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{title} - Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"{title} - Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.show()


def confusion_matrix(y_true, y_pred, num_classes=10):
    matrix = np.zeros((num_classes, num_classes), dtype=int)

    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label, pred_label] += 1

    return matrix


def print_classification_report(y_true, y_pred, title):
    print(f"\n{title} Classification Report")
    print("digit  precision  recall  f1-score  support")

    for digit in range(10):
        tp = np.sum((y_true == digit) & (y_pred == digit))
        fp = np.sum((y_true != digit) & (y_pred == digit))
        fn = np.sum((y_true == digit) & (y_pred != digit))
        support = np.sum(y_true == digit)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        print(
            f"{digit:>5}  {precision:>9.4f}  {recall:>6.4f}  "
            f"{f1_score:>8.4f}  {support:>7}"
        )


def plot_confusion_matrix(matrix, title):
    plt.figure(figsize=(8, 7))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(10))
    plt.yticks(np.arange(10))

    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            plt.text(col, row, matrix[row, col], ha="center", va="center", color=color)

    plt.tight_layout()
    plt.show()


def run_experiment(name, preprocess_fn, data):
    (x_train, y_train), (x_test, y_test) = data
    X_train, y_train_sub, X_val, y_val, X_test, y_test_sub = prepare_data(
        x_train,
        y_train,
        x_test,
        y_test,
        preprocess_fn,
    )

    model = build_model()
    print(f"\n{name} model")
    print(model.summary())

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train_sub,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test_sub, verbose=0)
    print(f"{name} test loss: {test_loss:.4f}")
    print(f"{name} test accuracy: {test_acc:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    matrix = confusion_matrix(y_test_sub, y_pred)
    print_classification_report(y_test_sub, y_pred, name)

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / f"mnist_ann_{name.lower().replace(' ', '_')}.keras"
    model.save(model_path)
    print(f"Saved model: {model_path}")

    plot_training_history(history, name)
    plot_confusion_matrix(matrix, f"{name} Confusion Matrix")

    return {"name": name, "test_loss": test_loss, "test_accuracy": test_acc}


def main():
    data = mnist.load_data()
    (x_train, _), _ = data

    print(f"x_train shape: {x_train.shape}")
    show_preprocessing_stages(x_train[0])

    results = [
        run_experiment("Raw Pixels", preprocess_raw, data),
        run_experiment("Edge Features", preprocess_edges, data),
    ]

    print("\nExperiment Summary")
    for result in results:
        print(
            f"{result['name']}: "
            f"loss={result['test_loss']:.4f}, "
            f"accuracy={result['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
