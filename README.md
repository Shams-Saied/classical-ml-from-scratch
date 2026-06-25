# Classical Machine Learning Algorithms From Scratch

Implementation and analysis of three fundamental machine learning algorithms from scratch as part of **Introduction to Machine Learning (Assignment 3)** at Alexandria University.

## Overview

This project focuses on understanding the mathematical foundations and practical implementation of classical machine learning algorithms without relying on high-level machine learning libraries for model construction.

The project includes:

- Decision Trees using Information Gain
- Naive Bayes for Discrete Features
- Gaussian Discriminant Analysis (GDA)
- Model evaluation and performance comparison
- Comparison with Scikit-learn implementations

---

## Project Structure

```
.
├── PartA_DecisionTree.ipynb
├── PartB_NaiveBayes.ipynb
├── PartC_GDA.ipynb
├── data/
│   ├── agaricus-lepiota.data
│   ├── adult.csv
│   ├── winequality-red.csv
│   └── winequality-white.csv
├── figures/
├── README.md
└── requirements.txt
```

---

# Part A — Decision Trees with Information Gain

## Dataset

### Mushroom Dataset (UCI)

- 8,124 samples
- 22 categorical features
- Binary classification:
  - Edible
  - Poisonous

## Features Implemented

### Data Preprocessing

- Missing value handling
- Categorical encoding
- Stratified train/validation/test split (70/15/15)

### Decision Tree Implementation

Implemented from scratch:

- Entropy calculation

[
H(S) = -\sum p_i \log_2(p_i)
]

- Information Gain

[
IG(S,A)=H(S)-\sum \frac{|S_v|}{|S|}H(S_v)
]

- Recursive tree construction
- Maximum depth control
- Majority voting for leaf nodes
- Prediction traversal

### Bonus Features

- Reduced Error Pruning
- Tree Structure Visualization

## Results

| Max Depth | Validation Accuracy |
| --------- | ------------------- |
| 3         | 99.6%               |
| 5         | 100%                |
| 7         | 100%                |
| 10        | 100%                |
| None      | 100%                |

### Final Test Performance

- Accuracy: **100%**
- Precision: **100%**
- Recall: **100%**
- F1 Score: **100%**

### Key Finding

The feature **odor** provided the highest information gain and became the root node of the decision tree.

---

# Part B — Naive Bayes for Discrete Features

## Dataset

### Adult Income Dataset

Binary classification:

- Income > 50K
- Income ≤ 50K

Only categorical features were used.

## Features Implemented

### Data Preprocessing

- Missing value handling
- One-hot encoding
- Feature selection
- Train/Validation/Test split (70/15/15)

### Naive Bayes Implementation

Implemented from scratch:

#### Class Priors

[
P(C_k)=\frac{N_k+\alpha}{N+\alpha K}
]

#### Feature Likelihoods

[
P(x_i|C_k)=
\frac{\text{count}(x_i,C_k)+\alpha}
{\text{count}(C_k)+\alpha M}
]

#### Prediction

[
\arg\max_k P(C_k)\prod_i P(x_i|C_k)
]

### Experiments

- Laplace smoothing analysis
- Feature selection analysis
- Probability calculations
- Comparison with Scikit-learn's MultinomialNB

## Results

### Validation Performance

| Metric           | Score |
| ---------------- | ----- |
| Accuracy         | 82%   |
| Precision (>50K) | 63%   |
| Recall (>50K)    | 58%   |
| F1-Score (>50K)  | 61%   |

### Test Accuracy

**81.25%**

### Smoothing Analysis

Tested:

- α = 0.1
- α = 0.5
- α = 1.0
- α = 2.0
- α = 5.0

Performance remained relatively stable across values due to the large dataset size.

### Comparison with Scikit-learn

Custom implementation achieved:

**99.98% prediction agreement** with Scikit-learn's Multinomial Naive Bayes implementation.

---

# Part C — Gaussian Discriminant Analysis

## Dataset

### Wine Quality Dataset

Combined:

- Red Wine Quality
- White Wine Quality

Multi-class classification on wine quality scores.

## Features Implemented

### Data Preprocessing

- Outlier clipping
- Feature standardization
- Stratified train/validation/test split
- Distribution visualization

### Gaussian Discriminant Analysis

Implemented from scratch:

#### Class Priors

[
\pi_k=\frac{N_k}{N}
]

#### Class Means

[
\mu_k=\frac{1}{N_k}\sum x_i
]

#### Covariance Matrices

- Shared covariance (LDA-style)
- Individual covariance (QDA-style)

### Model Variants

- Shared Covariance GDA
- Individual Covariance GDA

### Additional Analysis

- Normality testing
- Correlation analysis
- Covariance assumption comparison
- Feature distribution visualization

## Results

| Model                     | Accuracy |
| ------------------------- | -------- |
| Shared Covariance GDA     | 50.93%   |
| Individual Covariance GDA | 52.06%   |
| Scikit-learn LDA          | 50.93%   |
| Scikit-learn QDA          | 52.06%   |

### Key Findings

- Individual covariance matrices outperformed shared covariance matrices.
- Wine features do not fully satisfy Gaussian assumptions.
- Custom implementation produced identical performance to Scikit-learn's LDA and QDA.

---

# Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

---

# Installation

```bash
git clone https://github.com/your-username/classical-ml-algorithms-from-scratch.git

cd classical-ml-algorithms-from-scratch

pip install -r requirements.txt
```

---

# Running the Project

### Decision Tree

```bash
python PartA_DecisionTree.py
```

### Naive Bayes

```bash
python PartB_NaiveBayes.py
```

### Gaussian Discriminant Analysis

```bash
python PartC_GDA.py
```

---

# Learning Outcomes

This project provides hands-on experience with:

- Information Theory
- Entropy and Information Gain
- Probabilistic Classification
- Bayesian Learning
- Gaussian Generative Models
- Model Evaluation
- Hyperparameter Tuning
- Classical Machine Learning Foundations

---

## Course Information

**Alexandria University**
Faculty of Engineering

**Introduction to Machine Learning**

Assignment 3 — Classical Machine Learning Algorithms: Implementation and Analysis

Instructor: Dr. Marwan Torki
Teaching Assistant: Eng. Youssef El-Ebiary

---

## License

This repository is intended for educational purposes and academic learning.
