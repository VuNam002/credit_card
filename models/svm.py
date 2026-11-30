from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from utils.preprocessing import build_preprocessing_pipeline


def build_svm(random_state=42):
    prep = build_preprocessing_pipeline()
    clf = SVC(
        class_weight="balanced",
        probability=True,
        random_state=random_state,
    )
    return Pipeline([("prep", prep), ("clf", clf)])