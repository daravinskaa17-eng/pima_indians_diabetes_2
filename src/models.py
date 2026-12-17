"""Деревья и ансамбли (этапы 3–4), параметры подбираются только на train."""
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier
from .common import SEED, make_pipeline

ENSEMBLES = ["Random Forest", "LightGBM", "AdaBoost"]

class BalancedAdaBoost(AdaBoostClassifier):
    """AdaBoost с балансировкой весов отдельно в каждом обучающем фолде."""
    def fit(self, X, y, sample_weight=None):
        weights = compute_sample_weight(class_weight="balanced", y=y)
        if sample_weight is not None:
            weights = weights * np.asarray(sample_weight)
        return super().fit(X, y, sample_weight=weights)

def train_trees(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["roc_auc", "f1", "recall"]
    models, cv_results = {}, {}
    trees = {
        "DT Gini": DecisionTreeClassifier(criterion="gini", max_depth=3,
                    class_weight="balanced", random_state=SEED),
        "DT Entropy": DecisionTreeClassifier(criterion="entropy", max_depth=3,
                    class_weight="balanced", random_state=SEED),
        "DT min_leaf=10": DecisionTreeClassifier(min_samples_leaf=10,
                    class_weight="balanced", random_state=SEED),
    }
    for name, estimator in trees.items():
        pipeline = make_pipeline(estimator)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        cv_results[name] = {m: float(scores["test_" + m].mean()) for m in scoring}
        pipeline.fit(X_train, y_train)
        models[name] = pipeline

    return models, cv_results

def train_ensembles(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["roc_auc", "f1", "recall"]
    models, cv_results, best_params = {}, {}, {}
    # =================================================================
    # БЛОК 4. Ансамбли: подбор гиперпараметров и 5-fold CV
    # =================================================================
    # Сетки заданы заранее; Test не участвует ни в подборе, ни в CV.
    # SMOTE не используем: дисбаланс 1,87:1, применяем веса классов.
    candidates = {
        "Random Forest": (RandomForestClassifier(class_weight="balanced",
            random_state=SEED, n_jobs=2, oob_score=True),
            {"model__n_estimators": [100, 200, 300],
             "model__max_depth": [5, 10, None], "model__min_samples_leaf": [1, 4]}),
        "LightGBM": (LGBMClassifier(class_weight="balanced", random_state=SEED,
                                    n_jobs=2, verbosity=-1),
            {"model__n_estimators": [100, 300], "model__num_leaves": [7, 31],
             "model__learning_rate": [0.03, 0.05]}),
        "AdaBoost": (BalancedAdaBoost(random_state=SEED),
            {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.1, 0.5, 1.0]}),
    }
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(make_pipeline(estimator), grid, scoring=scoring,
                              refit="roc_auc", cv=cv, n_jobs=1)
        search.fit(X_train, y_train)
        models[name] = search.best_estimator_
        best_params[name] = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
        cv_results[name] = {m: float(search.cv_results_["mean_test_" + m][search.best_index_])
                            for m in scoring}
        print(name, "лучшая настройка:", best_params[name], "CV:", cv_results[name])

    # Дополнительный эксперимент Soft Voting: усредняем три вероятности.
    # Stacking не входит в вариант 7.
    voting = VotingClassifier(estimators=[
        ("rf", clone(models["Random Forest"])),
        ("lgbm", clone(models["LightGBM"])),
        ("ada", clone(models["AdaBoost"])),
    ], voting="soft")
    scores = cross_validate(voting, X_train, y_train, cv=cv, scoring=scoring)
    cv_results["Soft Voting"] = {m: float(scores["test_" + m].mean()) for m in scoring}
    voting.fit(X_train, y_train)
    models["Soft Voting"] = voting
    return models, cv_results, best_params

def train_models(X_train, y_train):
    trees, tree_cv = train_trees(X_train, y_train)
    ensembles, ensemble_cv, params = train_ensembles(X_train, y_train)
    return {**trees, **ensembles}, {**tree_cv, **ensemble_cv}, params
