"""Скачивание Pima Diabetes из OpenML, вариант 7."""
import argparse
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "diabetes.csv"


def download():
    try:
        import openml
        ds = openml.datasets.get_dataset(37)
        df, _, _, _ = ds.get_data(dataset_format="dataframe", target=None)
    except Exception as error:
        # Если API недоступен, берём тот же файл с сайта OpenML.
        print("Перехожу на ARFF:", type(error).__name__)
        from io import StringIO
        import requests
        from scipy.io import arff
        url = "https://www.openml.org/data/v1/download/37/diabetes.arff"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        df = pd.DataFrame(arff.loadarff(StringIO(response.text))[0])
        df["class"] = df["class"].str.decode("ascii")
    assert df.shape == (768, 9)
    assert (df["class"] == "tested_positive").sum() == 268
    df.to_csv(DATA, index=False)
    print("Сохранено 768 строк в data/diabetes.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["V7"], default="V7")
    parser.parse_args()
    download()
