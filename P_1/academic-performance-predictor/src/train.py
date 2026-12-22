from pathlib import Path
import joblib
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    build_preprocessor,
    build_targets_and_features,
    load_uci_dataset,
)


def main(config_path: str = "config/config.yaml", include_prior_grades: bool = False) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = load_uci_dataset(cfg["data"]["raw_path"], sep=cfg["data"].get("sep", ";"))
    drop_grades = [] if include_prior_grades else cfg["data"].get("leakage_cols", ["G1", "G2"])

    X, y_score, y_grad = build_targets_and_features(
        df=df,
        target_score=cfg["data"]["target_score"],
        pass_threshold=cfg["data"]["pass_threshold"],
        drop_grades=drop_grades,
    )

    test_size = cfg["split"]["test_size"]
    seed = cfg["split"]["random_state"]
    cv_folds = cfg["split"]["cv_folds"]

    X_train, X_test, y_score_train, y_score_test, y_grad_train, y_grad_test = train_test_split(
        X, y_score, y_grad, test_size=test_size, random_state=seed, stratify=y_grad
    )

    # --- 1. Scoring pattern regressor (G3) ---
    score_models = {
        "ridge": Ridge(alpha=1.0),
        "hgb_reg": HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, random_state=seed),
    }

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    best_reg_name, best_reg_pipe, best_mae = None, None, float("inf")

    for name, est in score_models.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", est)])
        cv_mae = -cross_val_score(pipe, X_train, y_score_train, cv=kf, scoring="neg_mean_absolute_error").mean()
        print(f"[Score/{name}] CV MAE: {cv_mae:.3f}")
        if cv_mae < best_mae:
            best_mae, best_reg_name, best_reg_pipe = cv_mae, name, pipe

    best_reg_pipe.fit(X_train, y_score_train)
    score_preds = best_reg_pipe.predict(X_test)
    print(
        f"Best Score Model ({best_reg_name}) -> Test MAE: {mean_absolute_error(y_score_test, score_preds):.3f}, "
        f"R2: {r2_score(y_score_test, score_preds):.3f}"
    )

    # --- 2. Graduation likelihood classifier (proxy: G3 >= threshold) ---
    grad_models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "hgb_clf": HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, random_state=seed),
    }

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    best_clf_name, best_clf_pipe, best_auc = None, None, -1.0

    for name, est in grad_models.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", est)])
        cv_auc = cross_val_score(pipe, X_train, y_grad_train, cv=skf, scoring="roc_auc").mean()
        print(f"[Grad/{name}] CV ROC-AUC: {cv_auc:.3f}")
        if cv_auc > best_auc:
            best_auc, best_clf_name, best_clf_pipe = cv_auc, name, pipe

    best_clf_pipe.fit(X_train, y_grad_train)
    grad_probs = best_clf_pipe.predict_proba(X_test)[:, 1]
    grad_preds = (grad_probs >= 0.5).astype(int)
    print(
        f"Best Grad Model ({best_clf_name}) -> Test ROC-AUC: {roc_auc_score(y_grad_test, grad_probs):.3f}, "
        f"F1: {f1_score(y_grad_test, grad_preds):.3f}"
    )

    # Save artifacts
    score_out = Path(cfg["artifacts"]["score_model_path"])
    grad_out = Path(cfg["artifacts"]["grad_model_path"])
    score_out.parent.mkdir(parents=True, exist_ok=True)
    grad_out.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_reg_pipe, score_out)
    joblib.dump(best_clf_pipe, grad_out)
    print(f"Saved models to {score_out} and {grad_out}")


if __name__ == "__main__":
    main(include_prior_grades=False)