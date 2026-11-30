from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from utils.preprocessing import build_preprocessing_pipeline


def build_logistic_regression(random_state=42):
    prep = build_preprocessing_pipeline()
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    return Pipeline([("prep", prep), ("clf", clf)])
