import numpy as np

from train import build_pipeline, load_model, save_model, split_by_snapshot


def test_pickle_roundtrip(tmp_path, listings):
    x_train, y_train, x_test, _ = split_by_snapshot(listings)
    pipe = build_pipeline(n_estimators=5, random_state=42, n_jobs=1)
    pipe.fit(x_train, y_train)

    path = tmp_path / "model.pkl"
    save_model(pipe, path)
    assert path.exists()

    restored = load_model(path)
    np.testing.assert_array_equal(restored.predict(x_test), pipe.predict(x_test))