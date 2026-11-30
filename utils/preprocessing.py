from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

target = "is_fraud"
drop_feature = ["transaction_id"]
number_feature = ["hours_since_last_txn","txn_count_last_24h", "distance_from_home_km", "card_age_months","customer_age", "account_balance_usd", "velocity_score", "merchant_risk_score", "amount_usd"]
number_time = ["time_of_day_hour", "day_of_week"]
number_boolean = ["is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt", "is_foreign_transaction"]
number_count = ["prior_disputes", "cvv_retry_count"] 
categorical_feature = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

def split_data(data, target = target, test_size = 0.2, val_size = 0.2, random_state = 42):
    x = data.drop(columns=[target]+drop_feature)
    y = data[target]

    # Tách test
    x_temp, x_test, y_temp, y_test = train_test_split(
        x,y,test_size=test_size, random_state=random_state, stratify=y
    )

    # Tách val
    val_ratio = val_size / (1-test_size)
    x_train, x_val, y_train, y_val =train_test_split(
        x_temp, y_temp, test_size=val_ratio,random_state=random_state, stratify=y_temp
    )
    
    return x_train, x_val, x_test, y_train, y_val, y_test

def build_preprocessing_pipeline():
    num_pipline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    nom_pipline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipline, number_feature),
        ("nom", nom_pipline, number_count + categorical_feature + number_boolean + number_time)
    ])

    return preprocessor
