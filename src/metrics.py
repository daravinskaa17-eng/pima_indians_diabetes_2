"""Оценка на test, матрицы ошибок, информационный выигрыш и важность."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.tree import plot_tree
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
from .common import save_figure, SEED

def evaluate(models, cv_results, X_train, y_train, X_test, y_test, folder):
    metrics = {}
    reports = []
    for name, model in models.items():
        predicted = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
        # G-mean учитывает полноту обоих классов: sqrt(TPR * TNR).
        result = {
            "CV ROC-AUC": cv_results[name]["roc_auc"],
            "CV F1": cv_results[name]["f1"],
            "CV Recall": cv_results[name]["recall"],
            "Train accuracy": accuracy_score(y_train, model.predict(X_train)),
            "Test accuracy": accuracy_score(y_test, predicted),
            "Test F1": f1_score(y_test, predicted, zero_division=0),
            "Test Recall": recall_score(y_test, predicted, zero_division=0),
            "Test Precision": precision_score(y_test, predicted, zero_division=0),
            "Test ROC-AUC": roc_auc_score(y_test, probability),
            "Test G-mean": float(np.sqrt((tp / (tp + fn)) * (tn / (tn + fp)))),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        }
        metrics[name] = result
        reports.append(f"{name}\n{classification_report(y_test, predicted, zero_division=0)}")
    if "Random Forest" in models:
        forest = models["Random Forest"].named_steps["model"]
        oob = forest.oob_decision_function_
        valid = np.isfinite(oob).all(axis=1) & (oob.sum(axis=1) > 0)
        metrics["Random Forest"]["OOB ROC-AUC"] = roc_auc_score(y_train[valid], oob[valid, 1])
        metrics["Random Forest"]["OOB accuracy"] = forest.oob_score_
    table = pd.DataFrame(metrics).T
    table.to_csv(folder / "metrics.csv", encoding="utf-8-sig", float_format="%.6f")
    (folder / "classification_reports.txt").write_text("\n\n".join(reports), encoding="utf-8")
    print(table.round(3).to_string())
    return metrics

def plot_matrix(metrics, name, filename, folder):
    m = metrics[name]
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    ConfusionMatrixDisplay(cm, display_labels=["Нет (0)", "Есть (1)"]).plot(
        ax=ax, cmap="Greens", colorbar=False, values_format="d")
    ax.grid(False)  # Без сетки поверх чисел матрицы.
    ax.set_title(name)
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Факт")
    save_figure(fig, folder, filename)

def interpret(models, metrics, best, X_train, X_test, folder):
    tree = models["DT Gini"].named_steps["model"]
    fig, ax = plt.subplots(figsize=(15, 7))
    plot_tree(tree, ax=ax, feature_names=list(X_train.columns),
              class_names=["Нет", "Есть"], filled=True, rounded=True, fontsize=9)
    save_figure(fig, folder, "04_tree.png")
    plot_matrix(metrics, "DT Gini", "05_tree_matrix.png", folder)
    plot_matrix(metrics, best, "06_best_matrix.png", folder)

    # SHAP применяем к лучшей по CV модели из RF и LightGBM:
    # это поддерживаемые TreeExplainer ансамбли.
    explanation_name = max(["Random Forest", "LightGBM"],
                           key=lambda n: metrics[n]["CV ROC-AUC"])
    fitted = models[explanation_name]
    model = fitted.named_steps["model"]
    X_explain = fitted[:-1].transform(X_test)
    importance = pd.Series(model.feature_importances_, index=X_explain.columns)
    importance = (importance / importance.sum()).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([x.replace("_", " ") for x in importance.index],
                   importance.to_numpy(), color="#258776")
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xlim(0, importance.max() * 1.28)
    ax.set_xlabel("Нормированная важность")
    ax.set_title(f"Важность признаков: {explanation_name}")
    save_figure(fig, folder, "07_importance.png")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_explain)
    # В разных версиях SHAP бинарный результат может быть списком или 3D.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif np.asarray(shap_values).ndim == 3:
        shap_values = shap_values[:, :, 1]
    shap.summary_plot(shap_values, X_explain, show=False, plot_size=(9, 5))
    plt.savefig(folder / "08_shap.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return explanation_name, importance.sort_values(ascending=False).to_dict(), float(tree.tree_.threshold[0]), str(X_train.columns[tree.tree_.feature[0]])

def root_information_gain(tree):
    """Уменьшение нечистоты в корне с учётом весов потомков.
    Для entropy это информационный выигрыш (IG); для Gini — снижение Gini.
    """
    t = tree.tree_
    left, right = t.children_left[0], t.children_right[0]
    if left < 0 or right < 0:
        return 0.0
    n = t.weighted_n_node_samples
    return float(t.impurity[0] - n[left]/n[0]*t.impurity[left] - n[right]/n[0]*t.impurity[right])

def permutation_table(model, X_test, y_test):
    """Уменьшение ROC-AUC при перемешивании столбца тестовой выборки.
    Это интерпретация, не подбор параметров или признаков.
    """
    result = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                    n_repeats=10, random_state=SEED, n_jobs=1)
    return pd.DataFrame({"Признак": X_test.columns, "Permutation": result.importances_mean,
                         "Std": result.importances_std}).sort_values("Permutation", ascending=False)
