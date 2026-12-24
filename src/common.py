from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
ZERO = ["plas", "pres", "skin", "insu", "mass"]
NAMES = ["Беременности", "Глюкоза", "Давление", "Кожная складка",
         "Инсулин", "ИМТ", "Наследственность", "Возраст"]


def load():
    df = pd.read_csv(ROOT / "data/diabetes.csv")
    X = df.drop(columns="class")
    y = (df["class"] == "tested_positive").astype(int)
    return X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def clean(X):
    # Нули заменяю только в пяти измерениях. Ноль беременностей допустим.
    X = X.copy()
    X[ZERO] = X[ZERO].replace(0, float("nan"))
    return X


def pipeline(model):
    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    return Pipeline([("fill", imputer), ("model", model)])


def show(name):
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / (name + ".png"), dpi=190, bbox_inches="tight")
    plt.show()


def matrix(y, pred, name):
    fig, ax = plt.subplots(figsize=(4.3, 3.4))
    ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["Нет", "Есть"], ax=ax,
        cmap="Blues", colorbar=False)
    ax.set(title=name, xlabel="Прогноз", ylabel="Фактически")
    show(name)
