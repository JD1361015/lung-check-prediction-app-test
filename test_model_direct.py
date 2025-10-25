import joblib
import numpy as np


import numpy as np

# Re-define your custom scaler so joblib can rebuild it
class StandardScalerNumPy:
    def __init__(self, with_mean=True, with_std=True, ddof=0):
        self.with_mean = with_mean
        self.with_std = with_std
        self.ddof = ddof
        self.mean_ = None
        self.var_ = None
        self.scale_ = None
        self.n_samples_seen_ = 0

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.n_samples_seen_ = X.shape[0]
        self.mean_ = np.mean(X, axis=0) if self.with_mean else np.zeros(X.shape[1])
        if self.with_std:
            self.var_ = np.var(X, axis=0, ddof=self.ddof)
            self.scale_ = np.sqrt(self.var_)
            self.scale_[self.scale_ == 0.0] = 1.0
        else:
            self.var_ = np.ones(X.shape[1])
            self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler has not been fitted.")
        Xc = X - self.mean_ if self.with_mean else X
        return Xc / self.scale_ if self.with_std else Xc 

# Load your trained model and scaler
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

features = [
    8.296, 1.819, 4.38, 1.96, 0.31, 0, 0, 0.2425,
    1.8346, 2.03750306, 0.530017136, 0.4940612, 0.29630355,
    0.014, 0.172, 0.003202742, 0, 0.556762463, 0, 0,
    0, 0, 0.945507956, 0.001997552, 1.271774786, 0.43546634, 0
]

# Convert to NumPy array and reshape (1 row, 27 columns)
X = np.array(features).reshape(1, -1)

# Apply your saved scaler (same one used in training)
X_scaled = scaler.transform(X)

# Predict probability of lung cancer
proba = model.predict_proba(X_scaled)[0, 1]

# Apply same threshold as training
threshold = 0.45
prediction = int(proba >= threshold)
label = "lung-cancer" if prediction == 1 else "non-cancer"

print(f"Predicted class: {label}")
print(f"Probability (lung-cancer): {proba:.4f}")
print(f"Threshold used: {threshold}")