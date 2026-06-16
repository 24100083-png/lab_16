import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load CIFAR10
(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.cifar10.load_data()

# Resize ảnh từ 32x32 -> 96x96
train_images = tf.image.resize(train_images, (96, 96))
test_images = tf.image.resize(test_images, (96, 96))

# Chuẩn hóa
train_images = train_images / 255.0
test_images = test_images / 255.0

# Mô hình MobileNetV2 pretrained
base_model = MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights='imagenet'
)

# Khóa trọng số đã học
base_model.trainable = False

# Xây dựng mô hình mới
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Hiển thị mô hình
model.summary()

# Huấn luyện
history = model.fit(
    train_images,
    train_labels,
    epochs=5,
    validation_data=(test_images, test_labels)
)

# Đánh giá
loss, acc = model.evaluate(test_images, test_labels)

print("Accuracy:", acc)

# Biểu đồ Accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['Train', 'Validation'])
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.show()

# Lưu model
model.save("transfer_learning_model.h5")