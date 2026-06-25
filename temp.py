# ==========================================================
# Gaussian Discriminant Analysis (Wine Quality Dataset)
# C1: Data Preparation & Visualization
# C2: GDA Implementation (Shared vs Individual covariance)
# C3: Analysis & Comparison with sklearn's LDA/QDA
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.stats import normaltest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# -------------------------------
# C1. Load Data (red + white)
# -------------------------------
df_red = pd.read_csv("winequality-red.csv", sep=";")
df_white = pd.read_csv("winequality-white.csv", sep=";")

# Option 1: Use only red or only white
# df = df_red.copy()

# Option 2: Combine both (recommended for more data)
df_red["type"] = "red"
df_white["type"] = "white"
df = pd.concat([df_red, df_white], axis=0).reset_index(drop=True)

print(f"Dataset shape: {df.shape}, Quality classes: {sorted(df['quality'].unique())}")

# Features (all 11 physicochemical are continuous)
features = df.columns.drop(["quality", "type"])
X = df[features].values
y = df["quality"].values

# -------------------------------
# Outlier handling (clip extreme values)
# -------------------------------
def clip_outliers(X, low=0.01, high=0.99):
    dfX = pd.DataFrame(X, columns=features)
    for c in dfX.columns:
        lo, hi = dfX[c].quantile([low, high])
        dfX[c] = dfX[c].clip(lo, hi)
    return dfX.values

X = clip_outliers(X)

# -------------------------------
# Standardization
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# 70/15/15 Stratified Split
# -------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print("Split sizes:", len(X_train), len(X_val), len(X_test))

# -------------------------------
# Visualization: Feature distributions
# -------------------------------
for f in features[:6]:  # at least 6 features
    plt.figure(figsize=(6,4))
    sns.kdeplot(data=df, x=f, hue="quality", fill=True, common_norm=False, alpha=0.4)
    plt.title(f"Feature distribution by Quality: {f}")
    plt.show()

# -------------------------------
# C2. GDA Implementation
# -------------------------------
class GaussianDiscriminantAnalysis:
    def __init__(self, shared_cov=True):
        self.shared_cov = shared_cov
    
    def fit(self, X, y):
        self.classes = np.unique(y)
        n, d = X.shape
        self.priors = {}
        self.means = {}
        self.covs = {}
        
        for c in self.classes:
            Xc = X[y == c]
            self.priors[c] = Xc.shape[0] / n
            self.means[c] = np.mean(Xc, axis=0)
            self.covs[c] = np.cov(Xc, rowvar=False, bias=True)
        
        if self.shared_cov:
            # Shared (pooled) covariance
            cov = np.zeros_like(self.covs[self.classes[0]])
            for c in self.classes:
                cov += self.priors[c] * self.covs[c]
            self.covs = {c: cov for c in self.classes}
    
    def predict(self, X):
        preds = []
        for x in X:
            scores = {}
            for c in self.classes:
                mean = self.means[c]
                cov = self.covs[c]
                prior = self.priors[c]
                
                # Regularization in case of singular covariance
                cov += np.eye(cov.shape[0]) * 1e-6
                inv = np.linalg.inv(cov)
                det = np.linalg.det(cov)
                
                diff = x - mean
                log_likelihood = -0.5 * (np.log(det) + diff.T @ inv @ diff)
                log_posterior = np.log(prior) + log_likelihood
                scores[c] = log_posterior
            preds.append(max(scores, key=scores.get))
        return np.array(preds)

# -------------------------------
# Train & Evaluate
# -------------------------------
gda_shared = GaussianDiscriminantAnalysis(shared_cov=True)
gda_shared.fit(X_train, y_train)
y_pred_shared = gda_shared.predict(X_test)

gda_individual = GaussianDiscriminantAnalysis(shared_cov=False)
gda_individual.fit(X_train, y_train)
y_pred_individual = gda_individual.predict(X_test)

print("\n--- GDA Results ---")
print("Shared covariance (LDA-like) Accuracy:", accuracy_score(y_test, y_pred_shared))
print("Individual covariance (QDA-like) Accuracy:", accuracy_score(y_test, y_pred_individual))

print("\nClassification Report (Shared):\n", classification_report(y_test, y_pred_shared))
print("\nClassification Report (Individual):\n", classification_report(y_test, y_pred_individual))

# Confusion matrices
sns.heatmap(confusion_matrix(y_test, y_pred_shared), annot=True, fmt="d")
plt.title("Confusion Matrix - Shared Covariance")
plt.show()

sns.heatmap(confusion_matrix(y_test, y_pred_individual), annot=True, fmt="d")
plt.title("Confusion Matrix - Individual Covariance")
plt.show()

# -------------------------------
# C3. Analysis
# -------------------------------
# Normality check
for f in features[:6]:
    stat, p = normaltest(df[f])
    print(f"Normality test for {f}: p={p:.4f}")

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[features].corr(), annot=False, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# sklearn LDA/QDA comparison
lda = LinearDiscriminantAnalysis()
qda = QuadraticDiscriminantAnalysis()

lda.fit(X_train, y_train)
qda.fit(X_train, y_train)

print("\n--- Sklearn Results ---")
print("LDA Accuracy:", accuracy_score(y_test, lda.predict(X_test)))
print("QDA Accuracy:", accuracy_score(y_test, qda.predict(X_test)))
