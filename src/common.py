"""Загрузка, разбиение, предобработка и графики (этапы 0–2)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

SEED = 42
TARGET = "Диабет"
ZERO_COLUMNS = ["Глюкоза", "Артериальное_давление", "Толщина_кожи", "Инсулин", "ИМТ"]
FEATURES = ["Беременности", *ZERO_COLUMNS, "Функция_родословной", "Возраст"]
plt.rcParams["font.family"] = "DejaVu Sans"
sns.set_theme(style="whitegrid", font="DejaVu Sans")
COLORS = ["#4c956c", "#e76f51"]

def split_data(df):
    """Split проводится до расчёта медиан, сохраняет пропорцию классов."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2,
                            stratify=df[TARGET], random_state=SEED)

def load_data(path):
    df = pd.read_csv(path)
    if list(df.columns) != FEATURES + [TARGET]:
        raise ValueError("У CSV неверные заголовки либо порядок столбцов. Используйте download_data.py.")
    if df.shape != (768, 9) or set(df[TARGET]) != {0, 1}:
        raise ValueError("Ожидается Pima Indians Diabetes: 768 строк, 8 признаков и бинарная цель.")
    return df

def save_figure(fig, folder, name):
    """Сохраняем цветной рисунок в PNG с высоким разрешением."""
    fig.tight_layout()
    fig.savefig(folder / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def replace_invalid_zeros(X):
    """Ноль допустим для беременностей, но не для пяти измерений."""
    X = X.copy()
    X[ZERO_COLUMNS] = X[ZERO_COLUMNS].replace(0, np.nan)
    return X

def explore_data(df, folder):
    print("Размер:", df.shape)
    print("Полные дубликаты:", df.duplicated().sum())
    print("Явные пропуски:", df.isna().sum().to_dict())
    print("Нули-заглушки:", (df[ZERO_COLUMNS] == 0).sum().to_dict())
    counts = df[TARGET].value_counts().reindex([0, 1])
    print("Классы:", counts.to_dict())
    fig, ax = plt.subplots(figsize=(8, 4.7))
    bars = ax.bar(["Нет диабета (0)", "Есть диабет (1)"], counts, color=COLORS)
    ax.bar_label(bars, labels=[f"{n} ({n / len(df):.1%})" for n in counts], padding=5)
    ax.set_ylim(0, counts.max() * 1.17)
    ax.set_ylabel("Количество наблюдений")
    ax.set_title("Распределение классов")
    save_figure(fig, folder, "01_classes.png")

    # Для EDA нули-заглушки исключаем; медианы пока не рассчитываем.
    eda = replace_invalid_zeros(df.drop(columns=TARGET)).assign(Диабет=df[TARGET])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, col in zip(axes, ["Глюкоза", "ИМТ"]):
        sns.boxplot(data=eda, x=TARGET, y=col, hue=TARGET, palette=COLORS,
                    legend=False, ax=ax)
        ax.set_xticks([0, 1], ["Нет", "Есть"])
        ax.set_title(col)
    save_figure(fig, folder, "02_boxplot.png")
    corr = eda.corr()
    fig, ax = plt.subplots(figsize=(9, 7.3))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Корреляции (нули-заглушки исключены)")
    save_figure(fig, folder, "03_correlations.png")
    return counts, corr[TARGET].drop(TARGET).to_dict()

def make_pipeline(model):
    # Внутри каждого фолда медиана считается только по обучающей части.
    # Масштабирование не требуется: деревья используют сравнение с порогами.
    return Pipeline([
        ("zeros", FunctionTransformer(replace_invalid_zeros, validate=False)),
        ("median", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("model", model),
    ])
