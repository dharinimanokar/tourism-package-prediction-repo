import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
import xgboost as xgb
import joblib
import mlflow

# Configure local MLflow instance tracking
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("MLOps_experiment")

# Xtrain/Xtest/ytrain/ytest are generated from the prior prep step
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

# Determine numerical and categorical columns dynamically
numeric_features = Xtrain.select_dtypes(include=[np.number]).columns.tolist()
if "CustomerID" in numeric_features:
    numeric_features.remove("CustomerID")
if "Unnamed: 0" in numeric_features:
    numeric_features.remove("Unnamed: 0")

categorical_features = Xtrain.select_dtypes(exclude=[np.number]).columns.tolist()

# Address target class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

# Pipelines preprocessing configuration
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features)
)

# Instantiating the primary classifier model pipeline
xgb_model = xgb.XGBClassifier(scale_pos_weight=class_weight, random_state=42, eval_metric="logloss")
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Fast parameter grid setup for automated CI workflows
param_grid = {
    "xgbclassifier__n_estimators": [50, 100],
    "xgbclassifier__max_depth": [3, 4, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1]
}

with mlflow.start_run():
    # Cross-validated grid parameter search execution
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Logging nested parameters
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_score_time"][i] if "std_score_time" in results else 0.0

        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)

    # Logging optimal model outputs in the active run context
    mlflow.log_params(grid_search.best_params_)
    best_model = grid_search.best_estimator_
    classification_threshold = 0.45

    # Calculating predictions with tuned probability thresholds
    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)

    # Metrics registration
    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1-score": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"]
    })

    # Save and output the resulting model artifact
    os.makedirs("tourism_package_prediction/deployment", exist_ok=True)
    model_path = "tourism_package_prediction/deployment/best_tourism_model.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model serialized and persisted successfully at {model_path}")
