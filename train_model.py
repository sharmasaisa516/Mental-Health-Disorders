
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -------------------------------
# 1. Load dataset
# -------------------------------

DATA_FILE = "FINAL_DATA.csv"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"{DATA_FILE} not found. Check your filename and folder."
    )

df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# -------------------------------
# 2. Select features and target
# -------------------------------

FEATURES = [
    "Sleep_Hours",
    "Stress_Level",
    "Work_Hours",
    "Physical_Activity_Hours"
]

TARGET = "Mental_Health_Condition"

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Keep only required columns and remove rows without target
data = df[required_columns].copy()
data = data.dropna(subset=[TARGET])

# Normalize target labels
data[TARGET] = (
    data[TARGET]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

data = data.dropna(subset=[TARGET])
data[TARGET] = data[TARGET].astype(int)

X = data[FEATURES]
y = data[TARGET]

print("\nTarget distribution:")
print(y.value_counts())

# -------------------------------
# 3. Preprocess features
# -------------------------------

# Convert numeric columns
numeric_features = [
    "Sleep_Hours",
    "Work_Hours",
    "Physical_Activity_Hours"
]

for col in numeric_features:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Encode stress level
stress_encoder = LabelEncoder()
stress_encoder.fit(["High", "Low", "Medium"])

X["Stress_Level"] = (
    X["Stress_Level"]
    .astype(str)
    .str.strip()
    .str.title()
)

X["Stress_Level"] = X["Stress_Level"].map({
    "Low": 1,
    "Medium": 2,
    "High": 3
})

# Impute missing values
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=FEATURES
)

# -------------------------------
# 4. Split data
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_imputed,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -------------------------------
# 5. Train Random Forest
# -------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -------------------------------
# 6. Evaluate model
# -------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["No", "Yes"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# -------------------------------
# 7. Save model files
# -------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(imputer, "models/scaler.pkl")
joblib.dump(stress_encoder, "models/encoders.pkl")

print("\nModel files saved successfully!")
print("Location: models/")
