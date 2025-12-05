🌿 Basil Leaf Classification
Deep Learning Model for Classifying Holy Basil (กะเพรา) & Sweet Basil (โหระพา)






ระบบจำแนกภาพใบกะเพรา vs ใบโหระพา ด้วย Convolutional Neural Network (CNN)
สามารถรันบน Google Colab / Jupyter Notebook ได้ทันที

📑 Table of Contents

Overview

Project Structure

Dataset Preparation

How to Run

Training the Model

Predicting New Images

Improving Accuracy

License

🔍 Overview

โปรเจ็กต์นี้ใช้ CNN ในการจำแนกรูปภาพใบไม้ 2 ประเภท

Holy Basil (กะเพรา)

Sweet Basil (โหระพา)

ใช้ TensorFlow/Keras + ImageDataGenerator พร้อม Augmentation
รองรับการทำนายภาพใหม่และนำโมเดลไป deploy ต่อได้

📁 Project Structure
basil-classification/
│
├── dataset/
│   ├── train/
│   │   ├── Holy Basil/
│   │   └── Sweet Basil/
│   ├── val/
│   │   ├── Holy Basil/
│   │   └── Sweet Basil/
│   └── test/
│       ├── Holy Basil/
│       └── Sweet Basil/
│
├── model/
│   └── basil_model.h5
│
├── notebook/
│   └── basil_classification.ipynb
│
└── README.md

🗂 Dataset Preparation
ถ้ามีเพียง 2 โฟลเดอร์เดิม:
Holy Basil/
Sweet Basil/


ให้แบ่งเป็น train / val / test ด้วยคำสั่งนี้ใน Colab:

!pip install split-folders

import splitfolders

splitfolders.ratio(
    "path_to_raw_dataset",
    output="dataset",
    seed=1337,
    ratio=(0.7, 0.2, 0.1)
)

🚀 How to Run (Google Colab)
1️⃣ ติดตั้งไลบรารี
!pip install tensorflow split-folders

2️⃣ Mount Google Drive (ถ้าใช้)
from google.colab import drive
drive.mount('/content/drive')

3️⃣ โหลด Dataset
data_root = "/content/dataset"

4️⃣ เตรียม ImageDataGenerator
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_gen = ImageDataGenerator(rescale=1/255., rotation_range=25, zoom_range=0.2)
val_gen   = ImageDataGenerator(rescale=1/255.)
test_gen  = ImageDataGenerator(rescale=1/255.)

train = train_gen.flow_from_directory("dataset/train", target_size=(150,150), batch_size=32)
val   = val_gen.flow_from_directory("dataset/val",   target_size=(150,150), batch_size=32)
test  = test_gen.flow_from_directory("dataset/test", target_size=(150,150), batch_size=32)

🧠 Training the Model (CNN)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

✨ Train
history = model.fit(
    train,
    epochs=20,
    validation_data=val
)

🖼 Predicting New Images
import numpy as np
from tensorflow.keras.preprocessing import image

img = image.load_img("sample.jpg", target_size=(150,150))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)
classes = ["Holy Basil", "Sweet Basil"]

print("Prediction:", classes[np.argmax(pred)])
