# 🧠 Deep Learning Project: CNN + RNN + GAN

## 📌 Overview
This project demonstrates the implementation of fundamental and advanced deep learning models using PyTorch. The objective is to understand and apply different neural network architectures for:
- Image Classification (CNN)
- Sequence Learning (RNN, LSTM, GRU)
- Image Generation (GAN)
The project is divided into three main parts: CNN, RNN, and GAN.
---
## 🖼️ Part A: CNN Image Classification
### 📊 Dataset
- Fashion-MNIST
- 60,000 training images
- 10,000 test images
- 10 classes of clothing items
- Image size: 28×28 (grayscale)
---
### 🧩 Models Implemented
#### 1. Custom CNN
- Convolutional Layers
- ReLU Activation
- MaxPooling Layers
- Dropout for regularization
- Fully Connected Layers

#### 2. Transfer Learning
- Pretrained ResNet18 model
- Frozen feature extraction layers
- Modified final classification layer
---
### 📈 Results

| Model | Test Accuracy |
|------|-------------|
| Custom CNN | ~89.88% |
| ResNet18 | ~85% |

---

### 📊 Visualizations
- Training Loss vs Epoch
- Training Accuracy vs Epoch
- Confusion Matrix
---
### 🧠 Observations
- Custom CNN performed better due to dataset simplicity
- Transfer learning model is more complex than required for Fashion-MNIST
---

## 🔁 Part B: Sequence Learning (RNN, LSTM, GRU)

### 📊 Dataset
- Synthetic sequence dataset
- Sequence length: 50
- Vocabulary size: 5000
- Binary classification task
---
### 🧩 Models Implemented
- Simple RNN
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)
---
### 📈 Results

| Model | Accuracy |
|------|--------|
| RNN | 72.40% |
| LSTM | 70.10% |
| GRU | 69.10% |
---
### 🧠 Observations
- RNN performed slightly better due to shorter sequences
- LSTM and GRU are generally better for long-term dependencies
- All models showed stable loss reduction
---
## 🎨 Part C: Generative Adversarial Network (GAN)
### 🧩 Architecture
#### Generator
- Input: Random noise (100-dim vector)
- Fully connected layers
- ReLU activation
- Output: 28×28 image

#### Discriminator
- Input: Image
- Fully connected layers
- ReLU activation
- Output: Real/Fake classification
---
### ⚙️ Training Strategy
- Alternating training:
  - Train Discriminator
  - Train Generator
- Loss function: Binary Cross Entropy
---
### 📈 Results
- Initial epochs: Noisy/random images
- Later epochs: Clearer shapes resembling clothing items
---
### 🖼️ Generated Samples
Images saved in `generated_images/` folder:
- epoch_1.png
- epoch_2.png
- ...
- epoch_5.png
---
### ⚠️ Challenges
- Mode collapse observed (similar images generated)

### ✅ Mitigation
- Balanced training of Generator and Discriminator
- Proper learning rate selection
---
## 📂 Project Structure
DeepLearningProject/
│
├── cnn.py
├── transfer_learning.py
├── rnn_models.py
├── gan.py
├── generated_images/

---
## ⚙️ Technologies Used
- Python
- PyTorch
- Torchvision
- Matplotlib
- Scikit-learn
---
## 🚀 How to Run the Project
### 1. Activate Virtual Environment
venv\Scripts\activate
### 2. Run CNN
python cnn.py
### 3. Run Transfer Learning
python transfer_learning.py
### 4. Run RNN Models
python rnn_models.py
### 5. Run GAN
python gan.py

---
## 📊 Final Results Summary

| Task | Best Model | Performance |
|-----|-----------|------------|
| Image Classification | CNN | ~89.88% |
| Sequence Learning | RNN | 72.40% |
| Image Generation | GAN | Improved over epochs |
---
## 📌 Conclusion
This project successfully demonstrates the implementation of:
- CNN for image classification
- RNN, LSTM, and GRU for sequence modeling
- GAN for image generation

It provides a strong understanding of deep learning architectures and their behavior.
---
## 👩‍💻 Author
- Name: Simsayed
- Course: Deep Learning
- Institution: NMAM Institute of Technology




