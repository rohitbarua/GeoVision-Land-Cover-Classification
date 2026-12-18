# 🌍 GeoVision: Explainable Deep Learning for Satellite-Based Land-Cover Classification

**GeoVision** is a deep-learning-based satellite image classification application that identifies land-cover categories from uploaded satellite images. It uses Convolutional Neural Networks (CNN) and transfer learning with MobileNetV2 to classify satellite imagery into 10 land-cover classes.

The application is deployed using **Streamlit Community Cloud**, allowing users to upload an image and receive predictions with confidence scores.

🔗 **Live Demo:** https://geovision-land-cover-classification-cggned99xjm3cshp2rvfck.streamlit.app/

---

## 🎯 Project Objectives

- Develop a deep learning model for satellite-based land-cover classification.
- Compare a custom CNN with the MobileNetV2 transfer-learning approach.
- Evaluate model performance using standard classification metrics.
- Apply Grad-CAM to interpret model predictions.
- Deploy an interactive web application for real-time image classification.

## 🛰️ Dataset

The project uses the **EuroSAT land-use and land-cover dataset**, consisting of satellite image patches belonging to 10 land-cover categories.

### Classes

1. AnnualCrop
2. Forest
3. HerbaceousVegetation
4. Highway
5. Industrial
6. Pasture
7. PermanentCrop
8. Residential
9. River
10. SeaLake

## 🧠 Methodology

### 1. Data Preprocessing
- Image loading and resizing.
- Image normalization and preprocessing.
- Label encoding and dataset preparation.
- Training and testing data separation.

### 2. Model Development

Two deep learning approaches were implemented:

**Custom CNN**
- Convolutional layers for spatial feature extraction.
- Pooling layers for dimensionality reduction.
- Fully connected layers for classification.

**MobileNetV2**
- Transfer learning using a pretrained MobileNetV2 backbone.
- Custom classification head for the 10 land-cover categories.
- Fine-tuning for satellite image classification.

### 3. Model Evaluation

Models were evaluated using:
- Accuracy
- Precision
- Recall
- Weighted F1-score
- Confusion Matrix
- Classification Report

## 📊 Model Performance

The following results were obtained during model evaluation.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 67.11% | 88.30% |
| Precision | 73.04% | 88.35% |
| Recall | 67.11% | 88.30% |
| Weighted F1-score | 64.45% | 88.23% |

**Best-performing model: MobileNetV2**

MobileNetV2 achieved substantially better classification performance than the custom CNN in the evaluated test set.

## 🔍 Explainable AI with Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was implemented to understand which image regions contribute to the model's predictions.

The visualization includes:

- Original satellite image
- Grad-CAM heatmap
- Heatmap overlay on the original image

This provides a visual interpretation of the regions influencing the model's classification decisions.

## 🌐 Streamlit Web Application

The trained MobileNetV2 model is integrated into an interactive Streamlit application.

### Application Features

- Upload satellite images in JPG or PNG format.
- Predict the land-cover category.
- Display prediction confidence.
- Visualize class-wise prediction probabilities.

🔗 **Try GeoVision:** https://geovision-land-cover-classification-cggned99xjm3cshp2vfck.streamlit.app/

## 🛠️ Technology Stack

- **Programming:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** NumPy
- **Image Processing:** OpenCV, Pillow
- **Visualization:** Matplotlib
- **Evaluation:** Scikit-learn
- **Deployment:** Streamlit Community Cloud
- **Version Control:** Git and GitHub

## 📁 Repository Structure

```text
GeoVision-Land-Cover-Classification/
│
├── app.py
├── GeoVision_MobileNetV2.keras
├── class_names.txt
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/rohitbarua/GeoVision-Land-Cover-Classification.git
```

### 2. Navigate to the project directory

```bash
cd GeoVision-Land-Cover-Classification
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 🔮 Future Improvements

- Experiment with additional transfer-learning architectures.
- Improve classification performance for visually similar land-cover categories.
- Extend the system to larger and higher-resolution satellite imagery.
- Explore geospatial integration for regional land-cover monitoring.
- Investigate model optimization for efficient inference.

## 👨‍💻 Author

**Rohit Barua**

M.Tech – Climate Science and Technology  
Indian Institute of Technology Bhubaneswar

B.Tech – Computer Science and Business Systems

**Areas of Interest:** Deep Learning | Computer Vision | Machine Learning | Geospatial AI

[GitHub Profile](https://github.com/rohitbarua) · [LinkedIn](https://www.linkedin.com/in/rohit-barua-29a91b20a)

---

*GeoVision — Explainable Deep Learning for Satellite-Based Land-Use and Land-Cover Mapping.*
