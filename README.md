# 🔢 Handwritten Digit Recognition Using CNN

An end-to-end Deep Learning project that recognizes handwritten digits from **0 to 9** using a **Convolutional Neural Network (CNN)** trained on the MNIST dataset. The project includes data exploration, preprocessing, an ANN baseline, CNN training and evaluation, real-world image preprocessing, and an interactive Streamlit web application.

---

## 📌 Project Overview

Handwritten digit recognition is a classic computer vision problem where a model learns to classify images of handwritten digits into one of 10 classes.

This project compares a traditional **Artificial Neural Network (ANN)** with a **Convolutional Neural Network (CNN)** and demonstrates how CNNs are better suited for image-based tasks because they can learn spatial features such as edges, curves, and shapes.

The final CNN model achieved **99.20% test accuracy** on the MNIST test dataset.

---

## ✨ Features

* Handwritten digit classification from `0` to `9`
* Exploratory Data Analysis (EDA)
* Image normalization and preprocessing
* ANN baseline model
* CNN-based digit classification
* Model performance comparison
* Confusion matrix and classification report
* Incorrect prediction analysis
* Confidence score for predictions
* Real-world uploaded image preprocessing
* Automatic background inversion
* Digit cropping and centering
* Interactive Streamlit web application

---

## 🗂️ Dataset

The project uses the **MNIST Handwritten Digit Dataset**.

The dataset contains:

* **60,000** training images
* **10,000** testing images
* Image size: **28 × 28 pixels**
* Image type: **Grayscale**
* Number of classes: **10**
* Classes: `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`

---

## 🔄 Project Workflow

```text
MNIST Dataset
      ↓
Exploratory Data Analysis
      ↓
Data Preprocessing
      ↓
ANN Baseline Model
      ↓
CNN Model
      ↓
Model Evaluation
      ↓
Save Trained Model
      ↓
Real-World Image Preprocessing
      ↓
Streamlit Web Application
      ↓
Digit Prediction
```

---

## 🧠 Model Architecture

The final CNN architecture consists of:

```text
Input Image (28 × 28 × 1)
          ↓
Conv2D — 32 Filters
          ↓
MaxPooling2D
          ↓
Conv2D — 64 Filters
          ↓
MaxPooling2D
          ↓
Flatten
          ↓
Dense — 128 Neurons
          ↓
Dropout — 30%
          ↓
Dense — 10 Classes
          ↓
Softmax Prediction
```

The model uses:

* **Optimizer:** Adam
* **Loss Function:** Sparse Categorical Crossentropy
* **Output Activation:** Softmax
* **Regularization:** Dropout
* **Training Callbacks:** Early Stopping and Model Checkpoint

---

## 📊 Model Performance

Two different neural-network architectures were trained and evaluated.

| Model | Test Accuracy |  Test Loss |
| ----- | ------------: | ---------: |
| ANN   |        90.27% |     0.3847 |
| CNN   |    **97.61%** | **0.0805** |

The CNN improved test accuracy from **97.76% to 99.20%** while also significantly reducing the test loss.

The improvement demonstrates the effectiveness of convolutional layers for learning spatial patterns in image data.

---

## 🖼️ Real-World Image Preprocessing

Images uploaded by users can differ significantly from MNIST images. Therefore, the application applies a custom preprocessing pipeline before making predictions.

```text
Uploaded Image
      ↓
Convert to Grayscale
      ↓
Detect Background
      ↓
Invert if Required
      ↓
Remove Background Noise
      ↓
Detect Digit Bounding Box
      ↓
Crop Digit
      ↓
Preserve Aspect Ratio
      ↓
Resize Digit
      ↓
Center on 28 × 28 Canvas
      ↓
Normalize Pixel Values
      ↓
CNN Prediction
```

This preprocessing helps convert real-world handwritten images into a format similar to the MNIST training data.

---

## 💻 Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib
* Scikit-learn
* Pillow
* Streamlit

---

## 📁 Project Structure

```text
handwritten-digit-recognition/
│
├── models/
│   └── digit_model.keras
│
├── notebooks/
│   └── digit_recognition.ipynb
│
├── screenshots/
│   └── app_demo.png
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/aranavmandani/digit-recognition
```

### 2. Navigate to the project directory

```bash
cd handwritten-digit-recognition
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

#### macOS / Linux

```bash
source .venv/bin/activate
```

#### Windows

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Run the Application

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will open in your browser.

Upload an image containing a handwritten digit from `0` to `9`, and the model will display:

* Predicted digit
* Prediction confidence
* Class probabilities

---

## 🔍 Model Evaluation

The CNN was evaluated using:

* Test accuracy
* Test loss
* Precision
* Recall
* F1-score
* Confusion matrix
* Incorrect prediction analysis
* Prediction confidence analysis

The final CNN achieved a test accuracy of **99.20%**.

---

## 🔮 Future Improvements

* Add an interactive drawing canvas
* Allow users to draw digits directly in the application
* Train with additional real-world handwritten data
* Apply data augmentation for better generalization
* Improve preprocessing for noisy photographs
* Support multiple-digit recognition
* Add digit detection using object detection
* Deploy the application publicly

---

## 👨‍💻 Author

**Aranav Mandani**

AI & Machine Learning Student

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐.
