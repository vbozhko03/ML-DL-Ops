import io
from train import clean_data, read_data, split_by_snapshot


class FakeS3:
    def __init__(self, csv_text):
        self.csv_text = csv_text
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.csv_text.encode())}


def test_read_data_from_s3_without_real_s3(listings):
    fake = FakeS3(listings.to_csv(index=False))
    result = read_data(fake, "test-bucket", "prepared/listings.csv")

    assert fake.calls == [("test-bucket", "prepared/listings.csv")]
    assert result.shape == listings.shape
    assert list(result.columns) == list(listings.columns)
    assert result["listing_id"].iloc[0] == "007"


def test_read_data_fallback_local(tmp_path, listings):
    local_csv = tmp_path / "listings.csv"
    listings.to_csv(local_csv, index=False)

    class BrokenS3:
        def get_object(self, **kwargs):
            raise OSError("network down")

    result = read_data(BrokenS3(), "bucket", "key.csv", local_path=local_csv)
    assert result.shape == listings.shape


def test_clean_data_drops_duplicates(listings):
    cleaned = clean_data(listings.copy())
    assert len(cleaned) == 12
    assert cleaned["price"].min() >= listings["price"].quantile(0.01)
    assert cleaned["price"].max() <= listings["price"].quantile(0.99)


def test_split_by_snapshot(listings):
    cleaned = clean_data(listings.copy())
    x_train, y_train, x_test, y_test = split_by_snapshot(cleaned)
    assert len(x_train) == 4
    assert len(x_test) == 4
    assert len(y_train) == 4
    assert len(y_test) == 4