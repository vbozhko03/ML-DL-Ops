import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from train import (
    FEATURE_COLS,
    LOCAL_PATH_DEFAULT,
    MODEL_PATH_DEFAULT,
    clean_data,
    load_model,
    make_s3_client,
    read_data,
)

load_dotenv()

PREDICTIONS_DIR = Path("predictions")
BASELINE_DATE = "2026-06-19"  # июнь - базовая выборка
NEW_DATE = "2026-09-17"    # сентябрь - новая выборка


def predict_for_date(df: pd.DataFrame, pipeline, snapshot_date: str) -> pd.DataFrame:
    """Делает предсказания для строк с заданной snapshot_date."""
    subset = df[df["snapshot_date"] == snapshot_date].copy()
    x = subset[FEATURE_COLS]
    subset["prediction"] = pipeline.predict(x)
    return subset


def main():
    access_key = os.getenv("ACCESS_KEY")
    key_id = os.getenv("KEY_ID")
    if not access_key or not key_id:
        raise ValueError("Не заданы переменные окружения ACCESS_KEY и KEY_ID!")

    s3_bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    s3_key = os.getenv("S3_KEY", "prepared/listings.csv")

    client = make_s3_client(access_key, key_id)
    df = read_data(client, s3_bucket, s3_key, LOCAL_PATH_DEFAULT)
    df = clean_data(df)

    pipeline = load_model(MODEL_PATH_DEFAULT)

    PREDICTIONS_DIR.mkdir(exist_ok=True)

    baseline = predict_for_date(df, pipeline, BASELINE_DATE)
    new = predict_for_date(df, pipeline, NEW_DATE)

    baseline_path = PREDICTIONS_DIR / "baseline.csv"
    new_path = PREDICTIONS_DIR / "new.csv"

    baseline.to_csv(baseline_path, index=False)
    new.to_csv(new_path, index=False)

    print(f"Baseline ({BASELINE_DATE}): {len(baseline)} rows -> {baseline_path}")
    print(f"New  ({NEW_DATE}): {len(new)} rows -> {new_path}")


if __name__ == "__main__":
    main()