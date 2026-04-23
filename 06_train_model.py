import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import pickle

# Load features
df = pd.read_csv("outputs/brand_features.csv")

# Drop rows with no label
df = df.dropna(subset=["label"])

print("Brands available for training:", len(df))
print("Label distribution:")
print(df["label"].value_counts())

# Feature columns — added luxury_hue_ratio from file5 fix
feature_columns = [
    "avg_hue",
    "avg_saturation",
    "avg_value",
    "warm_ratio",
    "cool_ratio",
    "dark_ratio",
    "muted_ratio",
    "luxury_hue_ratio",   # new — key signal for luxury detection
    "primary_hue",
    "primary_sat",
    "primary_val"
]

X = df[feature_columns].values
y = df["label"].values

# Encode labels to numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nLabel encoding:")
for i, cls in enumerate(encoder.classes_):
    print(f"  {i} → {cls}")

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ── SCALE FEATURES ───────────────────────────────────────────────────────────
# KNN is distance-based. Without scaling, hue (0–360) completely dominates
# over ratios (0–1), making the model almost entirely hue-driven.
# StandardScaler brings all features to the same mean/variance.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# ── TRAIN KNN ─────────────────────────────────────────────────────────────────
# n_neighbors=1 memorises training data exactly → overfits on small datasets.
# k=3 looks at 3 nearest neighbours and takes a majority vote — much more robust.
# If your dataset grows beyond ~100 brands, try k=5.
model = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.1f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# Save model, encoder, AND scaler
# app.py must use the scaler before calling model.predict()
with open("outputs/brand_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("outputs/label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

with open("outputs/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nSaved:")

print("     label = encoder.inverse_transform(model.predict(features_scaled))")