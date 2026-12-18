
import os
import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import load_data, split_data

# Wczytanie konfiguracji
load_dotenv()


def main():
    # Pobranie parametrów z pliku .env
    data_path = os.environ["DATA_PATH"]
    model_path = os.environ["MODEL_PATH"]
    results_path = os.environ["RESULTS_PATH"]
    test_size = float(os.environ["TEST_SIZE"])
    seed = int(os.environ["RANDOM_SEED"])

    # Wczytanie i podział danych
    df = load_data(data_path)

    X_train, X_test, y_train, y_test = split_data(
        df, test_size=test_size, seed=seed
    )

    # Wczytanie wytrenowanego modelu
    model = joblib.load(model_path)

    # Predykcja na zbiorze testowym
    y_pred = model.predict(X_test)

    # Obliczenie metryk
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    # Przygotowanie wyników
    results = f"Accuracy: {accuracy:.4f}\n\n{report}"

    # Zapis wyników
    with open(results_path, "w", encoding="utf-8") as file:
        file.write(results)

    print(results)
    print("Wyniki zapisano do pliku:", results_path)


if __name__ == "__main__":
    main()
