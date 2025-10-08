# train_model.py
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Path dataset (ubah sesuai folder kamu)
dataset_path = "dataset_kaggle/images"

IMG_SIZE = (64,64)
BATCH = 32
EPOCHS = 10

# Data generator untuk train & val
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen   = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    os.path.join(dataset_path, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical",
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    os.path.join(dataset_path, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical"
)

# Ambil jumlah kelas
num_classes = train_data.num_classes
print("Class indices:", train_data.class_indices)
print("Jumlah kelas:", num_classes)

# Model CNN sederhana
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# Training
history = model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

# Save model
model.save("sign_language_model.h5")
print("✅ Model tersimpan: sign_language_model.h5")
