import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def run_experiment(name, hidden_units, lr, batch_size, epochs, dropout_rate=0.0):
    tf.keras.utils.set_random_seed(42)
    model = Sequential([Input(shape=(X_train.shape[1],))])
    for units in hidden_units:
        model.add(Dense(units, activation='relu'))
        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"{name:28s} | Train Acc: {history.history['accuracy'][-1]*100:.2f}% | "
          f"Val Acc: {history.history['val_accuracy'][-1]*100:.2f}% | "
          f"Test Acc: {test_acc*100:.2f}%")
    return history

configs = [
    ("Underfitting (Small/Few Ep)", [4],           0.0005, 64, 15,  0.0),
    ("Balanced (Dropout Reg.)",     [32, 16],      0.001,  32, 50,  0.3),
    ("Overfitting (Deep/No Drop)",  [256, 128, 64], 0.01,  8,  80,  0.0),
]

histories = {}
print("Configuration Performance Summary:")
for name, units, lr, bs, ep, drop in configs:
    histories[name] = run_experiment(name, units, lr, bs, ep, drop)

fig, axes = plt.subplots(len(configs), 2, figsize=(12, 10))

for row, (name, hist) in enumerate(histories.items()):
    axes[row, 0].plot(hist.history['accuracy'], label='Train Acc')
    axes[row, 0].plot(hist.history['val_accuracy'], label='Val Acc')
    axes[row, 0].set_title(f"{name} - Accuracy")
    axes[row, 0].set_xlabel('Epochs')
    axes[row, 0].set_ylabel('Accuracy')
    axes[row, 0].legend()

    axes[row, 1].plot(hist.history['loss'], label='Train Loss')
    axes[row, 1].plot(hist.history['val_loss'], label='Val Loss')
    axes[row, 1].set_title(f"{name} - Loss")
    axes[row, 1].set_xlabel('Epochs')
    axes[row, 1].set_ylabel('Loss')
    axes[row, 1].legend()

plt.tight_layout()
plt.show()
