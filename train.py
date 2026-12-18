
import os
import joblib
from pathlib import Path
from dotenv import load_dotenv
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from data_prep import load_data, split_data

# Wczytanie konfiguracji
load_dotenv()


def main():
    # Pobranie parametrów z pliku .env
    data_path = os.environ["DATA_PATH"]
    model_path = os.environ["MODEL_PATH"]
    test_size = float(os.environ["TEST_SIZE"])
    seed = int(os.environ["RANDOM_SEED"])
    max_iter = int(os.environ["MAX_ITER"])

    # Wczytanie i podział danych
    df = load_data(data_path)

    X_train, X_test, y_train, y_test = split_data(
        df, test_size=test_size, seed=seed
    )

    # Utworzenie Pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=max_iter,
            random_state=seed
        ))
    ])

    # Trenowanie modelu
    model.fit(X_train, y_train)

    # Utworzenie katalogu i zapis modelu
    Path(model_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(model, model_path)

    print("Model został poprawnie wytrenowany.")
    print("Liczba obserwacji treningowych:", len(X_train))
    print("Model zapisano do:", model_path)


if __name__ == "__main__":
    main()
