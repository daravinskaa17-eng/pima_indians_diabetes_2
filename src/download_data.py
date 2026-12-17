"""Получает официальный OpenML Diabetes (ID 37), не храня данные в Git."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

FEATURE_MAP = {
    "preg": "Беременности", "plas": "Глюкоза", "pres": "Артериальное_давление",
    "skin": "Толщина_кожи", "insu": "Инсулин", "mass": "ИМТ",
    "pedi": "Функция_родословной", "age": "Возраст",
}
CLASSES = {"tested_negative": 0, "tested_positive": 1, "negative": 0,
           "positive": 1, "0": 0, "1": 1, "0.0": 0, "1.0": 1}

def normalize(X, y):
    """Переводит имена столбцов, но не изменяет значения и порядок строк."""
    X = X.copy()
    X.columns = [str(c).lower() for c in X.columns]
    missing = set(FEATURE_MAP) - set(X.columns)
    if missing:
        raise ValueError(f"В OpenML не найдены признаки: {missing}")
    result = X[list(FEATURE_MAP)].rename(columns=FEATURE_MAP).apply(pd.to_numeric)
    target = pd.Series(y).astype(str).str.strip().str.lower().map(CLASSES)
    if target.isna().any():
        raise ValueError("Неизвестные обозначения целевой переменной OpenML")
    result["Диабет"] = target.to_numpy(dtype=int)
    if result.shape != (768, 9) or result["Диабет"].value_counts().to_dict() != {0: 500, 1: 268}:
        raise ValueError("Размер или распределение классов не соответствует варианту 7.")
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["V7"], default="V7")
    parser.add_argument("--output", type=Path, default=Path("data/pima_indians_diabetes.csv"))
    args = parser.parse_args()
    bunch = fetch_openml(data_id=37, as_frame=True)
    data = normalize(bunch.data, bunch.target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, encoding="utf-8")
    print("Сохранено локально:", args.output, data.shape)

if __name__ == "__main__":
    main()
