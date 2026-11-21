"""
College Admission Prediction - Machine Learning Model
--------------------------------------------------------
This script:
1. Loads (or generates) a dataset of student admission records
2. Preprocesses the data
3. Splits it into training and testing sets
4. Trains a classification model (Logistic Regression)
5. Tests the model and reports performance metrics
6. Lets you predict admission for a new student

Requirements:
    pip install pandas numpy scikit-learn matplotlib seaborn --break-system-packages
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------------------------------
# STEP 1: Load or generate the admission dataset
# -----------------------------------------------------------------
def load_data(csv_path=None, n_samples=500, random_state=42):
    """
    If csv_path is provided, load a real dataset (must contain columns:
    'GPA', 'SAT_Score', 'Extracurricular_Score', 'Recommendation_Score', 'Admitted').

    Otherwise, generate a realistic synthetic admission dataset for demo purposes.
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        print(f"Loaded dataset from {csv_path} with {len(df)} records.")
        return df

    print("No CSV provided — generating a synthetic admission dataset for demonstration.")
    rng = np.random.default_rng(random_state)

    gpa = rng.normal(3.2, 0.4, n_samples).clip(1.5, 4.0)
    sat_score = rng.normal(1150, 150, n_samples).clip(700, 1600)
    extracurricular_score = rng.normal(5, 2, n_samples).clip(0, 10)
    recommendation_score = rng.normal(6, 2, n_samples).clip(0, 10)

    # Create an underlying "true" admission probability based on a weighted score
    weighted_score = (
        0.4 * (gpa / 4.0)
        + 0.35 * (sat_score / 1600)
        + 0.15 * (extracurricular_score / 10)
        + 0.10 * (recommendation_score / 10)
    )
    probability = 1 / (1 + np.exp(-12 * (weighted_score - 0.6)))  # sigmoid threshold
    admitted = rng.binomial(1, probability)

    df = pd.DataFrame({
        "GPA": np.round(gpa, 2),
        "SAT_Score": np.round(sat_score).astype(int),
        "Extracurricular_Score": np.round(extracurricular_score, 1),
        "Recommendation_Score": np.round(recommendation_score, 1),
        "Admitted": admitted,
    })
    return df


# -----------------------------------------------------------------
# STEP 2: Preprocess data
# -----------------------------------------------------------------
def preprocess(df, target_col="Admitted"):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns


# -----------------------------------------------------------------
# STEP 3: Train model
# -----------------------------------------------------------------
def train_model(X_train, y_train, model_type="logistic"):
    if model_type == "logistic":
        model = LogisticRegression(max_iter=1000)
    elif model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        raise ValueError("model_type must be 'logistic' or 'random_forest'")

    model.fit(X_train, y_train)
    return model


# -----------------------------------------------------------------
# STEP 4: Evaluate model
# -----------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Rejected", "Admitted"]))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected", "Admitted"],
                yticklabels=["Rejected", "Admitted"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("Confusion matrix saved as 'confusion_matrix.png'")

    return acc


# -----------------------------------------------------------------
# STEP 5: Predict admission for a new student
# -----------------------------------------------------------------
def predict_new_student(model, scaler, feature_names, student_dict):
    student_df = pd.DataFrame([student_dict], columns=feature_names)
    student_scaled = scaler.transform(student_df)
    prediction = model.predict(student_scaled)[0]
    probability = model.predict_proba(student_scaled)[0][1]

    result = "ADMITTED" if prediction == 1 else "NOT ADMITTED"
    print(f"\nPrediction for new student: {result}")
    print(f"Probability of admission: {probability * 100:.2f}%")
    return prediction, probability


# -----------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------
if __name__ == "__main__":
    # Change csv_path="your_file.csv" to use a real dataset instead of synthetic data
    df = load_data(csv_path=None, n_samples=500)

    print("\nSample of the dataset:")
    print(df.head())

    print("\nDataset summary:")
    print(df.describe())

    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    print("\nTraining Logistic Regression model...")
    model = train_model(X_train, y_train, model_type="logistic")

    print("\nEvaluating model on test data...")
    evaluate_model(model, X_test, y_test)

    # Example: predict admission chance for a new student
    new_student = {
        "GPA": 3.7,
        "SAT_Score": 1350,
        "Extracurricular_Score": 7.5,
        "Recommendation_Score": 8.0,
    }
    predict_new_student(model, scaler, feature_names, new_student)