from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.preprocessing import build_targets_and_features, load_uci_dataset


def risk_tier(probs: np.ndarray) -> list[str]:
    tiers = []
    for p in probs:
        if p < 0.50:
            tiers.append("high_support")
        elif p < 0.75:
            tiers.append("watchlist")
        else:
            tiers.append("on_track")
    return tiers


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

    _, X_test, _, y_score_test, _, y_grad_test = train_test_split(
        X,
        y_score,
        y_grad,
        test_size=cfg["split"]["test_size"],
        random_state=cfg["split"]["random_state"],
        stratify=y_grad,
    )

    reg = joblib.load(cfg["artifacts"]["score_model_path"])
    clf = joblib.load(cfg["artifacts"]["grad_model_path"])

    pred_score = np.clip(reg.predict(X_test), 0, 20)
    prob_pass = clf.predict_proba(X_test)[:, 1]
    pred_pass = (prob_pass >= 0.50).astype(int)

    abs_err = np.abs(y_score_test - pred_score)
    mae = mean_absolute_error(y_score_test, pred_score)

    # At-risk view (invert pass/fail so advisors see support recall/precision)
    y_risk = 1 - y_grad_test
    pred_risk = 1 - pred_pass
    tn, fp, fn, tp = confusion_matrix(y_risk, pred_risk, labels=[0, 1]).ravel()
    risk_recall = tp / (tp + fn) if (tp + fn) else 0.0
    risk_precision = tp / (tp + fp) if (tp + fp) else 0.0

    tiers = pd.Series(risk_tier(prob_pass)).value_counts().to_dict()

    n = len(X_test)
    within_2 = (abs_err <= 2).sum()
    within_3 = (abs_err <= 3).sum()
    actual_pass_rate = y_grad_test.mean()
    avg_pass_prob = prob_pass.mean()
    avg_fail_prob = 1 - avg_pass_prob

    print("=== 1. How Close Are the Grade Predictions? (0-20 Scale) ===")
    print(f"Average miss: {mae:.1f} points (out of 20)")
    print(f"Close calls (within 2 pts): {within_2} of {n} students ({within_2/n:.0%})")
    print(f"Roughly right (within 3 pts): {within_3} of {n} students ({within_3/n:.0%})")

    print("\n=== 2. Pass vs. Fail Likelihood (Class Overview) ===")
    print(f"Average predicted chance of PASSING: {avg_pass_prob:.0%}")
    print(f"Average predicted chance of FAILING: {avg_fail_prob:.0%}")
    print(f"Actual pass rate in this group:      {actual_pass_rate:.0%}")

    print("\n=== 3. Student Support Breakdown ===")
    print(f"Likely to Pass (on track):       {tiers.get('on_track', 0)} students")
    print(f"Borderline (keep an eye on):     {tiers.get('watchlist', 0)} students")
    print(f"Likely to Fail (needs support):  {tiers.get('high_support', 0)} students")

    print("\n=== 4. How Reliable Is the Early Warning? ===")
    print(f"Struggling students caught early: {tp} of {tp + fn} ({risk_recall:.0%})")
    print(f"False alarms (flagged but passed): {fp} students")
    print(f"Missed warnings (not flagged but failed): {fn} students")

    print("\n=== 5. Sample Student Forecasts (First 5 Students) ===")
    for i in range(min(5, n)):
        p_pass = prob_pass[i]
        p_fail = 1 - p_pass
        pred_g = pred_score[i]
        actual_g = y_score_test.iloc[i]
        outcome = "Passed" if y_grad_test.iloc[i] == 1 else "Failed"
        print(
            f"Student {i+1}: {p_pass:.0%} chance to pass / {p_fail:.0%} chance to fail | "
            f"Predicted score: {pred_g:.1f}/20 (Actual: {actual_g:.0f}/20 - {outcome})"
        )


if __name__ == "__main__":
    main(include_prior_grades=False)