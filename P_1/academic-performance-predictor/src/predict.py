import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data.columns = [c.strip() for c in data.columns]

    if "absences" in data.columns and "log_absences" not in data.columns:
        data["log_absences"] = np.log1p(data["absences"].clip(lower=0))
    if {"Dalc", "Walc"}.issubset(data.columns) and "total_alc" not in data.columns:
        data["total_alc"] = data["Dalc"] + data["Walc"]
    return data


def predict_students(
    students_df: pd.DataFrame,
    config_path: str = "config/config.yaml",
    pass_threshold: float = 0.50,
) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    reg = joblib.load(cfg["artifacts"]["score_model_path"])
    clf = joblib.load(cfg["artifacts"]["grad_model_path"])

    features = add_engineered_features(students_df)

    # Drop target/leakage columns if someone accidentally included them in custom input
    for col in ["G3", "G1", "G2"]:
        if col in features.columns:
            features = features.drop(columns=[col])

    pred_score = np.clip(reg.predict(features), 0, 20)
    prob_pass = clf.predict_proba(features)[:, 1]
    prob_fail = 1.0 - prob_pass

    rows = []
    for i in range(len(features)):
        p_pass = float(prob_pass[i])
        p_fail = float(prob_fail[i])
        score = float(pred_score[i])

        if p_pass >= 0.75:
            status = "Likely to Pass (on track)"
        elif p_pass >= pass_threshold:
            status = "Borderline (keep an eye on)"
        else:
            status = "Likely to Fail (needs support)"

        rows.append(
            {
                "student": f"Student {i + 1}",
                "chance_to_pass": f"{p_pass:.0%}",
                "chance_to_fail": f"{p_fail:.0%}",
                "predicted_score_20": round(score, 1),
                "verdict": status,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score custom student records.")
    parser.add_argument("--csv", type=Path, help="Path to CSV with custom student rows")
    parser.add_argument("--interactive", action="store_true", help="Prompt for a quick single student")
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv, sep=",")
        
        out = predict_students(df)
        print(out.to_string(index=False))
        return

    
    def ask(prompt: str, default, cast):
        raw = input(f"{prompt} [{default}]: ").strip()
        return default if raw == "" else cast(raw)

    record = {
        "school": ask("school (GP/MS)", "GP", str),
        "sex": ask("sex (F/M)", "F", str),
        "age": ask("age", 17, int),
        "address": ask("address (U/R)", "U", str),
        "famsize": ask("famsize (LE3/GT3)", "GT3", str),
        "Pstatus": ask("Pstatus (T/A)", "T", str),
        "Medu": ask("Medu (0-4)", 3, int),
        "Fedu": ask("Fedu (0-4)", 3, int),
        "Mjob": ask("Mjob", "other", str),
        "Fjob": ask("Fjob", "other", str),
        "reason": ask("reason", "course", str),
        "guardian": ask("guardian", "mother", str),
        "traveltime": ask("traveltime (1-4)", 1, int),
        "studytime": ask("studytime (1-4)", 2, int),
        "failures": ask("failures (0-4)", 0, int),
        "schoolsup": ask("schoolsup (yes/no)", "no", str),
        "famsup": ask("famsup (yes/no)", "yes", str),
        "paid": ask("paid (yes/no)", "no", str),
        "activities": ask("activities (yes/no)", "yes", str),
        "nursery": ask("nursery (yes/no)", "yes", str),
        "higher": ask("higher (yes/no)", "yes", str),
        "internet": ask("internet (yes/no)", "yes", str),
        "romantic": ask("romantic (yes/no)", "no", str),
        "famrel": ask("famrel (1-5)", 4, int),
        "freetime": ask("freetime (1-5)", 3, int),
        "goout": ask("goout (1-5)", 3, int),
        "Dalc": ask("Dalc (1-5)", 1, int),
        "Walc": ask("Walc (1-5)", 2, int),
        "health": ask("health (1-5)", 4, int),
        "absences": ask("absences", 4, int),
    }

    out = predict_students(pd.DataFrame([record]))
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()