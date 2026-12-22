from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_uci_dataset(csv_path: str, sep: str = ";") -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place UCI CSV there first.")
    df = pd.read_csv(path, sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df


def build_targets_and_features(
    df: pd.DataFrame,
    target_score: str = "G3",
    pass_threshold: int = 10,
    drop_grades: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    data = df.copy()

    if target_score not in data.columns:
        raise ValueError(f"Target column '{target_score}' missing from dataset.")

    # Scoring pattern target (0-20 scale)
    y_score = data[target_score].astype(float)

    # Proxy graduation likelihood (binary pass/fail threshold)
    y_grad = (y_score >= pass_threshold).astype(int)

    # Optional behavioral/scoring-pattern features (safe if columns exist)
    if "absences" in data.columns:
        data["log_absences"] = np.log1p(data["absences"].clip(lower=0))
    if {"Dalc", "Walc"}.issubset(data.columns):
        data["total_alc"] = data["Dalc"] + data["Walc"]
    if {"G1", "G2"}.issubset(data.columns) and not drop_grades:
        data["mid_term_trend"] = data["G2"] - data["G1"]

    cols_to_drop = [target_score]
    if drop_grades:
        cols_to_drop.extend([c for c in drop_grades if c in data.columns])

    X = data.drop(columns=cols_to_drop)
    return X, y_score, y_grad


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )