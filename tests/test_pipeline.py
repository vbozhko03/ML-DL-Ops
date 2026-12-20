import numpy as np

from train import build_pipeline, split_by_snapshot


def test_transform_fills_gaps(features, fitted_pipeline):
    transformed = fitted_pipeline.named_steps["preprocessor"].transform(features)
    assert transformed.shape[0] == len(features)
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()


def test_one_prediction_per_row(features, fitted_pipeline):
    prediction = fitted_pipeline.predict(features.head(5))
    assert prediction.shape == (5,)


def test_pipeline_fit_and_predict_count(listings):
    x_train, y_train, x_test, _ = split_by_snapshot(listings)
    pipe = build_pipeline(n_estimators=5, random_state=42, n_jobs=1)
    pipe.fit(x_train, y_train)
    preds = pipe.predict(x_test)
    assert len(preds) == len(x_test)