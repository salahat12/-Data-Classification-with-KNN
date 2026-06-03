# 🌸 Iris Classifier — Data Classification Using AI

> **Project 2** of the DecodeLabs Industrial Training Program | Batch 2026  
> *From rules to patterns — the machine now learns from data.*

---

## 📌 Overview

A supervised machine learning pipeline that classifies Iris flowers into 3 species using the **K-Nearest Neighbors (KNN)** algorithm. Built on the classic Iris benchmark dataset, this project demonstrates the complete ML workflow: load → split → scale → train → evaluate.

**Result: 100% Accuracy | F1 Score: 1.0000**

---

## 🧠 The Concept: From Rules to Learning

| | Project 1 (Rule-Based) | Project 2 (Supervised Learning) |
|---|---|---|
| **Logic source** | Written by programmer | Derived from data |
| **Matching type** | Exact keyword match | Pattern recognition |
| **Scalability** | Manual — add rules one by one | Automatic — learns from examples |
| **Flexibility** | Rigid | Generalizes to new data |

> *"We do not write the rules. We provide history, and the machine derives the logic."*

---

## ⚙️ Architecture: The IPO Pipeline

```
INPUT                   PROCESS                  OUTPUT
─────────────────────────────────────────────────────────
Iris Dataset       →    Train-Test Split    →    Confusion Matrix
Feature Scaling         KNN Algorithm            F1 Score
(150 samples,           (k=5, majority           Classification
 4 features,             vote)                    Report
 3 classes)
```

---

## 📊 The Dataset: Iris Benchmark

| Property | Value |
|---|---|
| Total Samples | 150 (balanced) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Features | 4 (Sepal Length, Sepal Width, Petal Length, Petal Width) |
| Split | 80% Train / 20% Test |

---

## ✅ Features

- 📥 **Dataset Loading** — Iris benchmark via scikit-learn
- ✂️ **Train-Test Split** — 80/20 with shuffle to remove order bias
- ⚖️ **Feature Scaling** — `StandardScaler` (mean=0, variance=1) for fair distance calculation
- 🤖 **KNN Model** — `KNeighborsClassifier(n_neighbors=5)` with majority vote
- 📈 **Full Validation** — Accuracy, F1 Score, Confusion Matrix, Classification Report
- 🔮 **Live Prediction** — Predict a single custom flower sample with class probabilities

---

## 🚀 Getting Started

### Install dependencies

```bash
pip install scikit-learn
```

### Run the classifier

```bash
python3 classifier.py
```

### Expected Output

```
============================================================
  PROJECT 2 — Data Classification Using AI (KNN)
============================================================

[DATASET]
  Samples    : 150
  Features   : 4
  Classes    : 3  → ['setosa', 'versicolor', 'virginica']

[SPLIT]
  Training samples : 120
  Testing  samples : 30

[SCALING]  StandardScaler applied → mean≈0, std≈1
[MODEL]    KNeighborsClassifier fitted  (k=5)

[RESULTS]
  Accuracy  : 100.00%
  F1 Score  : 1.0000  (weighted)

[CONFUSION MATRIX]
              setosa  versicolor  virginica
      setosa      10           0          0
  versicolor       0           9          0
   virginica       0           0         11

[LIVE PREDICTION]
  Input features : [5.1, 3.5, 1.4, 0.2]
  Predicted class: setosa
```

---

## 📁 Project Structure

```
decodelabs-ai-projects/
│
├── Project_1/
│   ├── chatbot.py
│   └── README.md
│
├── Project_2/
│   ├── classifier.py      ← Main ML pipeline
│   └── README.md          ← You are here
```

---

## 🔑 Key Concepts Demonstrated

- **Supervised Learning** — Training on labeled data (features + known class)
- **Train-Test Split** — Separating data to prevent overfitting
- **Feature Scaling** — StandardScaler ensures no feature dominates distance calculation
- **KNN Algorithm** — Proximity principle: classify by majority vote of k nearest neighbors
- **Confusion Matrix** — Visualizes TP, FP, FN, TN per class
- **F1 Score** — Harmonic mean of Precision & Recall; robust against imbalanced data

---

## 🧮 Why F1 Score over Accuracy?

```
Accuracy = (TP + TN) / Total         ← can be misleading on imbalanced data
F1 Score = 2 × (Precision × Recall)  ← honest metric, harder to fake
               (Precision + Recall)
```

In imbalanced datasets, a model predicting the majority class always gets high accuracy — **F1 exposes this lie**.

---

## 🛣️ What's Next (Project 3 Preview)

Project 2 works on **tabular data** (rows and columns).  
Project 3 moves to **visual data** — pixels, images, and Deep Learning with CNNs.

```
Project 2:  [5.1, 3.5, 1.4, 0.2]  →  KNN  →  "Setosa"     (Tabular)
Project 3:  [[pixels...]]          →  CNN  →  "Cat/Dog"     (Computer Vision)
```

---

## 🏷️ Built With

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![DecodeLabs](https://img.shields.io/badge/DecodeLabs-Batch_2026-green?style=flat-square)

---

## 📄 License

This project is part of the **DecodeLabs Industrial Training Kit**.  
Built for educational and portfolio purposes.

---

*"In imbalanced data, accuracy is a lie. We must look deeper."*  
**— DecodeLabs, Module 02**
