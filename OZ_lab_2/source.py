import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings('ignore')

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)


(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)


model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("\n" + "="*60)
print("МОДЕЛЬ СТВОРЕНО")
print("="*60)
model.summary()


if not os.path.exists('mnist_improved_model.keras'):
    print("\nТренування покращеної моделі...")

    # Аугментація даних
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=3,
        validation_data=(x_test, y_test),
        verbose=1
    )

    model.save('mnist_improved_model.keras')
    print("Модель збережено як 'mnist_improved_model.keras'")

    # Графіки навчання
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Тренувальна')
    plt.plot(history.history['val_accuracy'], label='Валідаційна')
    plt.title('Точність моделі')
    plt.xlabel('Епоха')
    plt.ylabel('Точність')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Тренувальна')
    plt.plot(history.history['val_loss'], label='Валідаційна')
    plt.title('Функція втрат')
    plt.xlabel('Епоха')
    plt.ylabel('Втрати')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    model = keras.models.load_model('mnist_improved_model.keras')
    print("\nМодель завантажено з диска.")

# Оцінка
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nТочність на тестовому наборі MNIST: {test_acc:.4f}")

# ------------------------------
# 4. ПОКРАЩЕНА ФУНКЦІЯ ДЛЯ ФОТОГРАФІЙ
# ------------------------------
def prepare_photo_image(image_path):
    """
    Спеціальна обробка для фотографій рукописних цифр
    """
    # Завантаження зображення
    img_color = cv2.imread(image_path)
    if img_color is None:
        raise ValueError(f"Не вдалося завантажити {image_path}")

    # Конвертація у відтінки сірого
    img = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    # Гаусове розмиття для видалення шуму
    img = cv2.GaussianBlur(img, (5, 5), 0)

    # Адаптивна порогова обробка
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 11, 2)

    # Знаходження контурів
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("Не вдалося знайти цифру на зображенні")

    # Знаходимо найбільший контур
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Вирізаємо цифру з відступом
    padding = 10
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(img.shape[1] - x, w + 2 * padding)
    h = min(img.shape[0] - y, h + 2 * padding)

    digit = img[y:y + h, x:x + w]

    # Зміна розміру до 28x28
    target_size = 28
    if digit.shape[0] > digit.shape[1]:
        new_h = target_size
        new_w = int(digit.shape[1] * (target_size / digit.shape[0]))
    else:
        new_w = target_size
        new_h = int(digit.shape[0] * (target_size / digit.shape[1]))

    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Розміщення в центрі
    final_img = np.zeros((target_size, target_size), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    final_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = digit

    # Нормалізація
    final_img = final_img.astype('float32') / 255.0

    # Додаємо виміри
    final_img = np.expand_dims(final_img, axis=-1)
    final_img = np.expand_dims(final_img, axis=0)

    return final_img


def prepare_simple_image(image_path):
    """
    Проста обробка для чітких зображень (сканів)
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Не вдалося завантажити {image_path}")

    # Інверсія (чорне на білому -> біле на чорному)
    img = cv2.bitwise_not(img)

    # Зміна розміру
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Нормалізація
    img = img.astype('float32') / 255.0

    # Додаємо виміри
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    return img


test_folder = "test_images"
if not os.path.exists(test_folder):
    os.makedirs(test_folder)
    print(f"\nСтворено папку '{test_folder}'")
    print("Помістіть туди ваші фотографії цифр і запустіть програму знову.")
else:
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(test_folder)
                   if f.lower().endswith(image_extensions)]

    if len(image_files) == 0:
        print(f"\nПапка '{test_folder}' порожня.")
        print("Будь ласка, додайте зображення рукописних цифр.")
    else:
        print(f"\nЗнайдено {len(image_files)} зображень у папці '{test_folder}':")
        print("=" * 70)

        results = []

        for i, fname in enumerate(sorted(image_files), 1):
            path = os.path.join(test_folder, fname)
            print(f"\n{i}. Обробка файлу: {fname}")

            try:
                # Спробуємо покращену обробку
                img_prepared = prepare_photo_image(path)

                # Передбачення
                prediction = model.predict(img_prepared, verbose=0)
                predicted_digit = np.argmax(prediction)
                confidence = np.max(prediction)

                results.append((fname, predicted_digit, confidence))

                print(f"   ✅ Результат: цифра {predicted_digit} (впевненість: {confidence:.3f})")

                # Візуалізація
                plt.figure(figsize=(10, 4))

                # Оригінальне фото
                original = cv2.imread(path)
                original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                plt.subplot(1, 3, 1)
                plt.imshow(original_rgb)
                plt.title(f"Оригінал", fontsize=10)
                plt.axis('off')

                # Оброблена цифра
                plt.subplot(1, 3, 2)
                processed_display = img_prepared.squeeze()
                plt.imshow(processed_display, cmap='gray')
                plt.title(f"Після обробки\nПрогноз: {predicted_digit}", fontsize=10)
                plt.axis('off')

                # Ймовірності
                plt.subplot(1, 3, 3)
                colors = ['red' if i == predicted_digit else 'steelblue' for i in range(10)]
                bars = plt.bar(range(10), prediction[0], color=colors)
                plt.title(f"Ймовірності (впевненість: {confidence:.3f})", fontsize=10)
                plt.xticks(range(10))
                plt.ylim(0, 1)
                plt.grid(axis='y', alpha=0.3)

                # Додаємо значення на графік
                for bar, val in zip(bars, prediction[0]):
                    if val > 0.05:
                        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                                 f'{val:.2f}', ha='center', va='bottom', fontsize=8)

                plt.tight_layout()
                plt.show()

            except Exception as e:
                print(f"   ❌ ПОМИЛКА: {e}")
                # Спробуємо просту обробку як запасний варіант
                try:
                    print("   Спробую альтернативний метод обробки...")
                    img_prepared = prepare_simple_image(path)
                    prediction = model.predict(img_prepared, verbose=0)
                    predicted_digit = np.argmax(prediction)
                    confidence = np.max(prediction)

                    results.append((fname, predicted_digit, confidence))
                    print(f"   ✅ Результат (альт.): цифра {predicted_digit} (впевненість: {confidence:.3f})")

                    # Візуалізація для альтернативного методу
                    plt.figure(figsize=(10, 4))
                    original = cv2.imread(path)
                    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                    plt.subplot(1, 2, 1)
                    plt.imshow(original_rgb)
                    plt.title(f"Оригінал", fontsize=10)
                    plt.axis('off')

                    plt.subplot(1, 2, 2)
                    processed_display = img_prepared.squeeze()
                    plt.imshow(processed_display, cmap='gray')
                    plt.title(f"Оброблена (просто)\nПрогноз: {predicted_digit}", fontsize=10)
                    plt.axis('off')
                    plt.tight_layout()
                    plt.show()

                except Exception as e2:
                    print(f"   ❌ Альтернативний метод також не спрацював: {e2}")

        # Виведення підсумкової таблиці результатів
        if results:
            print("\n" + "=" * 70)
            print("ПІДСУМКОВІ РЕЗУЛЬТАТИ РОЗПІЗНАВАННЯ:")
            print("=" * 70)
            print(f"{'№':<3} {'Назва файлу':<35} {'Цифра':<8} {'Впевненість':<10}")
            print("-" * 70)
            for idx, (fname, digit, conf) in enumerate(results, 1):
                print(f"{idx:<3} {fname:<35} {digit:<8} {conf:.3f}")

            # Поради
            print("\n" + "=" * 70)
            print("ПОРАДИ ДЛЯ ПОКРАЩЕННЯ РОЗПІЗНАВАННЯ:")
            print("=" * 70)
            print("✓ Фотографуйте при хорошому освітленні (денне світло)")
            print("✓ Використовуйте контрастні кольори (чорна ручка, білий папір)")
            print("✓ Цифра має займати більшу частину кадру")
            print("✓ Тримайте камеру паралельно паперу")
            print("✓ Уникайте тіней на цифрі")
            print("✓ Пишіть цифру чітко, без нахилів")