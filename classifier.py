from pathlib import Path

import pandas as pd
from models.HistGradientBoostingClassifier import build_hist_gradient_boosting
from models.LogisticRegression import build_logistic_regression
from models.RandomForestClassifier import build_random_forest
from models.svm import build_svm
from models.XGBoost import build_xgboost
from utils.artifacts import (
    build_run_info,
    create_run_dir,
    save_json,
    save_model,
)
from utils.evaluation import evaluate_model, find_threshold
from utils.preprocessing import split_data
from utils.tuning import grid_search

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "credit_card_fraud_2026.csv"

TEST_SIZE = 0.2
VAL_SIZE = 0.2
RANDOM_STATE = 42

MODEL = {
    "random_forest": build_random_forest,
    "logistic_regression": build_logistic_regression,
    "svm": build_svm,
    "hist_gradient_boosting": build_hist_gradient_boosting,
    "xgboost": build_xgboost,
}

PARAM_GRID = {
    "random_forest": {
        "clf__max_depth": [None, 20],
        "clf__min_samples_leaf": [20, 50, 100],
    },
    "logistic_regression": {
        "clf__C": [0.01, 0.1, 1, 10],
    },
    "svm": {
        "clf__C": [0.1, 1, 10],
    },
    "hist_gradient_boosting": {
        "clf__max_depth": [2,3],
        "clf__min_samples_leaf": [20,100],
        "clf__l2_regularization": [0.0, 1.0],
    },
    "xgboost": {
        "clf__max_depth": [3, 5],
        "clf__min_child_weight": [1, 5],
        "clf__subsample": [0.8, 1.0],
    },
}


def main():
    data = pd.read_csv(DATA_PATH)
    x_train, x_val, x_test, y_train, y_val, y_test = split_data(
        data, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=RANDOM_STATE
    )

    run_dir = create_run_dir(BASE_DIR)
    save_json(
        build_run_info(
            DATA_PATH,
            data,
            test_size=TEST_SIZE,
            val_size=VAL_SIZE,
            random_state=RANDOM_STATE,
            models=list(MODEL),
        ),
        run_dir / "run_info.json",
    )

    summary = []
    for name, build_fn in MODEL.items():
        print(f"Tuning {name}...")
        pipeline = build_fn(random_state=RANDOM_STATE)

        # 1. Tuning tren train (CV ben trong train)
        grid = grid_search(pipeline, PARAM_GRID[name], x_train, y_train, cv=3)
        best_model = grid.best_estimator_

        # 2. Chon nguong tren val
        threshold, val_precision, val_recall = find_threshold(best_model, x_val, y_val)

        # 3. Danh gia cuoi cung tren test
        metrics = evaluate_model(best_model, x_test, y_test, threshold=threshold)
        metrics["val_precision"] = val_precision
        metrics["val_recall"] = val_recall
        metrics["cv_pr_auc"] = float(grid.best_score_)

        save_model(best_model, run_dir / "model" / f"{name}.joblib")
        save_json({**metrics, "best_params": grid.best_params_}, run_dir / f"{name}_metrics.json")

        summary.append({"model": name, **metrics, "best_params": str(grid.best_params_)})

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(run_dir / "summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"\nSaved to: {run_dir}")


if __name__ == "__main__":
    main()