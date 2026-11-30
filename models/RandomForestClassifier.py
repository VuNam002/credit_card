from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from utils.preprocessing import build_preprocessing_pipeline


def build_random_forest(random_state=42):
    prep = build_preprocessing_pipeline()
    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=random_state,
    )
    return Pipeline([("prep", prep), ("clf", clf)])