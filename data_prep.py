
import os
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

# Wczytanie konfiguracji
load_dotenv()


# Wczytanie danych z pliku CSV
def load_data(path):
    return pd.read_csv(path)


# Podział danych na zbiór treningowy i testowy
def split_data(df, test_size, seed):
    target = os.environ["TARGET_COLUMN"]

    X = df.drop(columns=[target])
    y = df[target]

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )
