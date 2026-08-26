# 🫁 Multi-Class Chest X-Ray Disease Classification Using VGG16

## 📌 Project Overview

This project is a deep learning-based chest X-ray image classification system developed using **VGG16 Transfer Learning**.

The model classifies chest X-ray images into four different categories:

- COVID-19
- Lung Opacity
- Normal
- Viral Pneumonia

The project includes data preprocessing, class balancing using oversampling, image augmentation, transfer learning with VGG16, model evaluation, and deployment using Streamlit.

---

## 🎯 Objectives

The main objectives of this project are:

- Classify chest X-ray images into four classes.
- Handle class imbalance using oversampling.
- Improve model generalization using image augmentation.
- Use VGG16 transfer learning for image classification.
- Evaluate the model using multiple classification metrics.
- Deploy the trained model using a Streamlit web application.

---

## 📂 Dataset

The project uses the **COVID-19 Radiography Database** dataset.

### Classes

| Class | Description |
|---|---|
| COVID | COVID-19 chest X-ray images |
| Lung_Opacity | Lung opacity images |
| Normal | Normal chest X-ray images |
| Viral Pneumonia | Viral pneumonia chest X-ray images |

Dataset source:

**COVID-19 Radiography Database – Kaggle**

https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

---

## 🔄 Project Workflow

```text
COVID-19 Radiography Dataset
            ↓
       Data Exploration
            ↓
       Data Preprocessing
            ↓
     Train/Validation/Test Split
            ↓
       Class Distribution
            ↓
        Oversampling
            ↓
     Image Augmentation
            ↓
      VGG16 Transfer Learning
            ↓
          Training
            ↓
        Validation
            ↓
       Model Evaluation
            ↓
 Classification Report
            ↓
    Confusion Matrix
            ↓
    Individual Image Testing
            ↓
       Streamlit Deployment
