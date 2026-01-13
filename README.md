# Iris Classifier (Decision Tree)

## Overview
This project demonstrates an end-to-end supervised machine learning workflow using the classic Iris dataset.  
A Decision Tree classifier is trained to predict the species of an iris flower based on four numerical features using scikit-learn.

The project was completed as part of the **AI Fundamentals** module assessment.

---

## Dataset
The Iris dataset contains 150 samples of iris flowers with the following features:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

Each sample belongs to one of three species:
- Setosa
- Versicolor
- Virginica

The dataset is loaded directly from `scikit-learn`.

---

## Project Structure
```text
iris-classifier/
├── data/                 # Empty (Iris is loaded from scikit-learn)
├── notebooks/
│   └── iris_model.ipynb  # Step-by-step walkthrough
├── src/
│   └── train.py          # Reproducible CLI training script
├── tests/
│   └── test_train.py     # Basic pytest accuracy check
├── outputs/              # Generated outputs (confusion matrix)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
