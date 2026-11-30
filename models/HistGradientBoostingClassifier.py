from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from utils.preprocessing import (
    categorical_feature,
    number_boolean,
    number_count,
    number_feature,
    number_time,
)


def build_hgb_preprocessing():
    cat_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,  
    )

    return ColumnTransformer(
        [
            ("cat", cat_encoder, categorical_feature),
            ("rest", "passthrough", number_feature + number_time + number_boolean + number_count),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_hist_gradient_boosting(random_state=42):
    prep = build_hgb_preprocessing()
    clf = HistGradientBoostingClassifier(
        categorical_features=categorical_feature,  # bao HGB cot nao la phan loai
        class_weight="balanced",
        learning_rate=0.05,
        max_iter=500,
        early_stopping=True,  # tu dung khi validation loss khong giam nua
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=random_state,
    )
    return Pipeline([("prep", prep), ("clf", clf)])
