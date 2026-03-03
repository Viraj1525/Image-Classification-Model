# 🫁 Pneumonia Detection using CNN (Chest X-Ray Classification)

A Deep Learning project that detects **Pneumonia from Chest X-Ray images** using a Convolutional Neural Network (CNN) built with TensorFlow and Keras.

---

## 🚀 Project Overview

This project uses a Convolutional Neural Network (CNN) to classify chest X-ray images into:

- ✅ Normal
- 🦠 Pneumonia

The model is trained on labeled chest X-ray datasets and learns to identify patterns associated with pneumonia infections.

---

## 🧠 Model Architecture

The CNN model consists of:

1. Convolution Layer (32 filters, 3x3 kernel, ReLU)
2. Max Pooling Layer
3. Second Convolution Layer (32 filters, 3x3 kernel, ReLU)
4. Max Pooling Layer
5. Flatten Layer
6. Fully Connected Dense Layer (128 units, ReLU)
7. Output Layer (1 unit, Sigmoid activation)

Loss Function: `binary_crossentropy`  
Optimizer: `Adam`  
Evaluation Metric: `Accuracy`

---

## 📂 Dataset Structure

The dataset directory must follow this structure:

```
datasets/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── test/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── val/
        ├── NORMAL/
        └── PNEUMONIA/
```

---

## 📦 Installation

Install required dependencies:

```bash
pip install tensorflow
pip install keras
pip install numpy
```

---

## 🏗️ Data Preprocessing

- Image resizing to 64x64
- Rescaling pixel values (1./255)
- Data augmentation:
  - Shear
  - Zoom
  - Horizontal Flip

---

## 🏋️ Model Training

The CNN is trained using:

```python
cnn.fit(x=training_set, validation_data=test_set, epochs=25)
```

After training, the model is saved as:

```
pneumonia_detector.h5
```

---

## 🔍 Making Predictions

Single image prediction workflow:

1. Load image
2. Resize to 64x64
3. Convert to array
4. Expand dimensions
5. Predict using trained model

Output:

- `pneumonia`
- `normal`

---

## 📊 Model Output

The model outputs probability values using sigmoid activation:

- Value close to 1 → Pneumonia
- Value close to 0 → Normal

---

## ⚠️ Important Notes

- This project is for educational purposes.
- Not intended for real-world medical diagnosis.
- Always consult a licensed healthcare professional for medical decisions.

---

## 🔥 Future Improvements

- Use Transfer Learning (ResNet, VGG16, EfficientNet)
- Increase input resolution (128x128 or 224x224)
- Add dropout layers
- Implement early stopping
- Deploy as a web application
- Add Grad-CAM visualization for interpretability

---

## 👨‍💻 Author

Viraj Agrawal  
AI/ML Developer | Deep Learning Enthusiast  

---

## ⭐ If you found this project useful

Give it a star on GitHub ⭐