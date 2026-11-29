"""Tune a Random Forest with grid search, log every run to MLflow, evaluate, and save the best model."""
import os, json, joblib
# Opt-out of the MLflow filesystem backend maintenance exception.
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import pandas as pd
import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---- 1. Load train and test data from the artifacts folder ----
train = pd.read_csv("artifacts/train.csv")
test = pd.read_csv("artifacts/test.csv")
Xtr, ytr = train.drop(columns="ProdTaken"), train["ProdTaken"]
Xte, yte = test.drop(columns="ProdTaken"), test["ProdTaken"]

# ---- 2. Identify categorical and numeric columns ----
cat = Xtr.select_dtypes(exclude="number").columns.tolist()
num = [c for c in Xtr.columns if c not in cat]

# ---- 3. Preprocessing: impute missing values, one-hot encode categories ----
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
])

# ---- 4. Model: Random Forest with balanced class weights (targets are imbalanced) ----
pipe = Pipeline([("pre", pre),
                 ("clf", RandomForestClassifier(random_state=42, class_weight="balanced"))])

# Hyperparameter grid to search (12 combinations x 5 folds).
grid = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [10, 20, None],
    "clf__min_samples_split": [2, 5],
}

# ---- 5. Experiment tracking with MLflow (local file store) ----
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("tourism-wellness")

with mlflow.start_run(run_name="rf_grid_search"):
    # Cross-validated search that optimises F1 on the training data only.
    gs = GridSearchCV(pipe, grid, cv=5, scoring="f1", n_jobs=-1)
    gs.fit(Xtr, ytr)

    # Log every tuned combination as a nested run, so all tuning results are visible.
    for i, p in enumerate(gs.cv_results_["params"]):
        with mlflow.start_run(nested=True, run_name=f"combo_{i}"):
            mlflow.log_params(p)
            mlflow.log_metric("cv_f1", gs.cv_results_["mean_test_score"][i])

    # ---- 6. Evaluate the best model on the held-out test set ----
    best = gs.best_estimator_
    pred = best.predict(Xte)
    proba = best.predict_proba(Xte)[:, 1]
    metrics = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
               "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
               "roc_auc": roc_auc_score(yte, proba)}

    # Log the winning parameters and the test metrics to the parent run.
    mlflow.log_params(gs.best_params_)
    mlflow.log_metrics(metrics)
    print("Best params:", gs.best_params_)
    print(json.dumps(metrics, indent=2))

# ---- 7. Save the best model so the pipeline can commit it ----
os.makedirs("models", exist_ok=True)
joblib.dump(best, "models/best_model.joblib")
print("Model saved to models/best_model.joblib")
