import pytest
from data_prep import load_data, split_data


@pytest.fixture
def df(monkeypatch):
    monkeypatch.setenv("TARGET_COLUMN", "target")
    return load_data("data/wine.csv")


# Test 1 – poprawność proporcji podziału
def test_split_sizes(df):
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=0.2, seed=42
    )

    assert len(X_train) == 142
    assert len(X_test) == 36


# Test 2 – zachowanie liczby obserwacji
def test_total_size(df):
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=0.2, seed=42
    )

    assert len(X_train) + len(X_test) == len(df)


# Test 3 – obsługa pustego zbioru danych
def test_empty_data(df):
    empty_df = df.iloc[0:0]

    with pytest.raises(ValueError):
        split_data(empty_df, test_size=0.2, seed=42)