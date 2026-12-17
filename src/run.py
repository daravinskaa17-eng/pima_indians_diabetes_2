"""Полный запуск: python -m src.run (из корня репозитория)."""
import argparse
import json
from pathlib import Path
import sklearn
import lightgbm
import shap
from .common import load_data, split_data, explore_data, ZERO_COLUMNS
from .models import train_models, ENSEMBLES
from .metrics import evaluate, interpret, permutation_table

def main():
    parser = argparse.ArgumentParser(description="ЛР 6, вариант 7")
    parser.add_argument("csv", nargs="?", type=Path,
                        default=Path("data/pima_indians_diabetes.csv"))
    parser.add_argument("output", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df = load_data(args.csv)
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    counts, corr = explore_data(df, figures)
    X_train, X_test, y_train, y_test = split_data(df)
    print("Train / Test:", len(y_train), len(y_test))
    models, cv_results, best_params = train_models(X_train, y_train)
    # Модель выбираем по CV, не по тестовой выборке.
    best = max(ENSEMBLES, key=lambda n: cv_results[n]["roc_auc"])
    metrics = evaluate(models, cv_results, X_train, y_train, X_test, y_test, args.output)
    explanation_name, importance, threshold, root = interpret(
        models, metrics, best, X_train, X_test, figures)
    permutation_table(models[best], X_test, y_test).to_csv(args.output / "permutation.csv", index=False, encoding="utf-8-sig")
    result = {
        "shape": list(df.shape), "duplicates": int(df.duplicated().sum()),
        "nan": int(df.isna().sum().sum()), "zeros": {c: int((df[c] == 0).sum()) for c in ZERO_COLUMNS},
        "classes": {str(k): int(v) for k, v in counts.items()},
        "train": len(y_train), "test": len(y_test), "corr": corr,
        "best": best, "explanation": explanation_name, "importance": importance,
        "root": root, "threshold": threshold, "params": best_params, "metrics": metrics,
        "versions": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                     "shap": shap.__version__},
    }
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print("Лучшая модель по CV:", best)
    print("Графики и результаты сохранены:", args.output.resolve())

if __name__ == "__main__":
    main()
