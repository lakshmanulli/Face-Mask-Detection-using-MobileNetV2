# 😷 Face Mask Detection using Deep Learning

## 📌 Project Overview

This project detects whether a person is wearing a face mask in real time using a Convolutional Neural Network (CNN) built with TensorFlow/Keras. The model is trained on a Face Mask Detection dataset containing approximately **7,553 images** and uses OpenCV for webcam-based face detection.

---

## 🚀 Features

- Detects faces from webcam
- Classifies each face as:
  - ✅ With Mask
  - ❌ Without Mask
- Supports multiple face detection
- Displays prediction confidence
- Real-time webcam detection
- Saves the trained model for future use

---

## 📂 Project Structure

```
FaceMaskDetection/
│
├── dataset/
│   ├── with_mask/
│   └── without_mask/
│
├── models/
│   ├── face_mask_detector.keras
│
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── images/
```

---

## 🛠 Technologies Used

- Python 3.x
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/FaceMaskDetection.git
```

Move into the project directory:

```bash
cd FaceMaskDetection
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## 📁 Dataset

Organize the dataset as shown below:

```
dataset/
│
├── with_mask/
│      image1.jpg
│      image2.jpg
│      ...
│
└── without_mask/
       image1.jpg
       image2.jpg
       ...
```

---

## ▶️ Training the Model

Run:

```bash
python train.py
```

After training, the model will be saved in the **models/** folder.

---

## 🎥 Real-Time Prediction

Run:

```bash
python predict.py
```

The webcam will open automatically.

Press **Q** to exit.

---

## 🧠 Model Architecture

The CNN consists of:

- Conv2D (32 Filters)
- MaxPooling2D
- Conv2D (64 Filters)
- MaxPooling2D
- Conv2D (128 Filters)
- MaxPooling2D
- Flatten
- Dense (128)
- Dropout (0.5)
- Dense (2, Softmax)

---

## 📊 Performance

Typical performance on the dataset:

| Metric | Value |
|---------|-------|
| Training Accuracy | 95%–99% |
| Validation Accuracy | 93%–98% |
| Classes | 2 |
| Image Size | 128 × 128 |

---

## 📸 Output

The application detects faces in real time and displays:

- 🟩 Green box → With Mask
- 🟥 Red box → Without Mask
- Confidence percentage

Example:

```
With Mask (98.75%)
Without Mask (96.42%)
```

---

## 📦 Requirements

```
tensorflow
opencv-python
numpy
matplotlib
scikit-learn
```

Install using:

```bash
pip install -r requirements.txt
```

---

## 🔮 Future Improvements

- Use MobileNetV2 for higher accuracy
- Deploy using Flask or Streamlit
- Convert model to TensorFlow Lite
- Deploy on Raspberry Pi
- Improve detection under low-light conditions

---

## 👨‍💻 Author

**Lakshman Lucky**

Aspiring Data Scientist | Machine Learning Enthusiast

---

## 📄 License

This project is licensed under the MIT License.
