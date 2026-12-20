import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

S3_BUCKET_DEFAULT = "mlops26-course-bucket"
S3_KEY_DEFAULT = "prepared/listings.csv"
LOCAL_PATH_DEFAULT = Path("data/listings.csv")
MODEL_PATH_DEFAULT = Path("model.pkl")

NUM_COLS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CAT_COLS = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURE_COLS = NUM_COLS + CAT_COLS


def make_s3_client(access_key: str, key_id: str):
    return boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=key_id,
        aws_secret_access_key=access_key,
        region_name="ru-central1",
    )


def read_s3_csv(client, bucket: str, key: str) -> pd.DataFrame:
    response = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"], dtype={"listing_id": str})


def read_data(client, bucket: str, key: str, local_path: Path | None = None) -> pd.DataFrame:
    """Читает CSV из S3, при ошибке — локальную копию (если указана)."""
    try:
        print("Пытаемся прочитать данные из S3...")
        return read_s3_csv(client, bucket, key)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f"Ошибка S3: {type(error).__name__}. Читаем локально.")
        return pd.read_csv(local_path, dtype={"listing_id": str})


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """drop_duplicates + фильтрация price по 1%/99% квантилям."""
    df = df.drop_duplicates()
    lower = df["price"].quantile(0.01)
    upper = df["price"].quantile(0.99)
    df = df[(df["price"] >= lower) & (df["price"] <= upper)]
    return df


def split_by_snapshot(df: pd.DataFrame):
    """Разбиение по snapshot_date: март → train, сентябрь → test."""
    train = df[df["snapshot_date"] == "2026-03-21"]
    test = df[df["snapshot_date"] == "2026-09-17"]
    x_train = train[FEATURE_COLS].copy()
    y_train = train["price"]
    x_test = test[FEATURE_COLS].copy()
    y_test = test["price"]
    return x_train, y_train, x_test, y_test


def build_pipeline(
    n_estimators: int = 100,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUM_COLS),
        ("cat", categorical_transformer, CAT_COLS),
    ])
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", model),
    ])


def evaluate(pipeline: Pipeline, x, y) -> dict:
    preds = pipeline.predict(x)
    return {
        "mae": float(mean_absolute_error(y, preds)),
        "r2": float(r2_score(y, preds)),
    }


def save_model(pipeline: Pipeline, path: Path = MODEL_PATH_DEFAULT) -> None:
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)


def load_model(path: Path = MODEL_PATH_DEFAULT) -> Pipeline:
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    access_key = os.getenv("ACCESS_KEY")
    key_id = os.getenv("KEY_ID")
    if not access_key or not key_id:
        raise ValueError("Не заданы переменные окружения ACCESS_KEY и KEY_ID!")

    s3_bucket = os.getenv("S3_BUCKET", S3_BUCKET_DEFAULT)
    s3_key = os.getenv("S3_KEY", S3_KEY_DEFAULT)
    model_path = Path(os.getenv("MODEL_PATH", str(MODEL_PATH_DEFAULT)))

    client = make_s3_client(access_key, key_id)
    df = read_data(client, s3_bucket, s3_key, LOCAL_PATH_DEFAULT)
    df = clean_data(df)
    print(f"Размер: {df.shape}")

    x_train, y_train, x_test, y_test = split_by_snapshot(df)
    print(f"Train: {x_train.shape}, Test: {x_test.shape}")

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    metrics = evaluate(pipeline, x_test, y_test)
    print("Метрики модели на тестовой выборке (Сентябрь):")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"R2: {metrics['r2']:.2f}")

    print(f"Сохранение модели в {model_path.absolute()}...")
    save_model(pipeline, model_path)
    print(f"Размер файла: {model_path.stat().st_size / (1024 * 1024):.2f} МБ")


if __name__ == "__main__":
    main()