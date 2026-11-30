from sklearn.pipeline import Pipeline
from utils.preprocessing import build_preprocessing_pipeline
from xgboost import XGBClassifier


def build_xgboost(random_state=42):
    prep = build_preprocessing_pipeline()
    clf = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        # Xử lý mất cân bằng: số ca không gian lận / số ca gian lận ≈ 19661 / 339 ≈ 58
        scale_pos_weight=58,
        eval_metric="aucpr",
        n_jobs=1,  # GridSearchCV đã chạy song song rồi
        random_state=random_state,
    )
    return Pipeline([("prep", prep), ("clf", clf)])
