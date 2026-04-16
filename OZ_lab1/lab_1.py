import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Вимкнути oneDNN

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# Вимкнути логування TensorFlow
tf.get_logger().setLevel('ERROR')


(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Train:", x_train.shape, y_train.shape)
print("Test: ", x_test.shape, y_test.shape)


x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

x_train = x_train.reshape(-1, 28 * 28)
x_test  = x_test.reshape(-1, 28 * 28)


model = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.summary()


model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2,
    verbose=1  # Можна змінити на 0, щоб приховати прогрес
)


test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")


plt.figure()
plt.plot(history.history["accuracy"], label="Точність навчання")
plt.plot(history.history["val_accuracy"], label="Точність валідації")
plt.title("Графік навчання")
plt.xlabel("Епоха")
plt.ylabel("Точність")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.plot(history.history["loss"], label="Loss навчання")
plt.plot(history.history["val_loss"], label="Loss валідації")
plt.title("Графік втрат (loss)")
plt.xlabel("Епоха")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()


x_test_img = (x_test.reshape(-1, 28, 28) * 255).astype("uint8")

pred = model.predict(x_test, verbose=0)
pred_labels = np.argmax(pred, axis=1)

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test_img[i], cmap="gray")
    plt.title(f"True: {y_test[i]}\nPred: {pred_labels[i]}")
    plt.axis("off")
plt.suptitle("Приклади розпізнавання")
plt.tight_layout()
plt.show()

model.save("mnist_model.keras")
print("Модель збережено як 'mnist_model.keras'")