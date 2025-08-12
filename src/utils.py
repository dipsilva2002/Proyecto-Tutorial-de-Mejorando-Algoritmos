from __future__ import annotations
import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sqlalchemy import create_engine

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt


load_dotenv()


ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
for d in [DATA_RAW, DATA_PROCESSED, MODELS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

def db_connect():
    url = os.getenv('DATABASE_URL')
    if not url:
        raise ValueError("DATABASE_URL no está definido en .env")
    engine = create_engine(url)
    engine.connect()
    return engine

def fetch_diabetes_from_url(url: str) -> Tuple[pd.DataFrame, pd.Series]:

    df = pd.read_csv(url)
    raw_path = DATA_RAW / "diabetes.csv"
    try:
        df.to_csv(raw_path, index=False)
    except Exception:
        pass

    target_col = os.getenv("TARGET_COL", "Outcome")
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe en el CSV. Columnas: {list(df.columns)}")

    y = df[target_col]
    X = df.drop(columns=[target_col])
    X = X.select_dtypes(include=[np.number]).copy()
    return X, y

def fetch_diabetes_from_db(
    engine,
    table_name: str,
    target_col: str,
    where: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    query = f'SELECT * FROM "{table_name}"'
    if where:
        query += f" WHERE {where}"
    df = pd.read_sql(query, engine)

    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe en la tabla {table_name}. "
                         f"Columnas: {list(df.columns)}")

    y = df[target_col]
    X = df.drop(columns=[target_col])
    X = X.select_dtypes(include=[np.number]).copy()
    return X, y

def save_splits(X_train, X_test, y_train, y_test):
    X_train.to_csv(DATA_PROCESSED / "X_train.csv", index=False)
    X_test.to_csv(DATA_PROCESSED / "X_test.csv", index=False)
    pd.DataFrame({"target": y_train}).to_csv(DATA_PROCESSED / "y_train.csv", index=False)
    pd.DataFrame({"target": y_test}).to_csv(DATA_PROCESSED / "y_test.csv", index=False)

def load_splits_if_exist():
    files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    if not all((DATA_PROCESSED / f).exists() for f in files):
        return None
    X_train = pd.read_csv(DATA_PROCESSED / "X_train.csv")
    X_test = pd.read_csv(DATA_PROCESSED / "X_test.csv")
    y_train = pd.read_csv(DATA_PROCESSED / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_PROCESSED / "y_test.csv").squeeze()
    if isinstance(y_train, pd.DataFrame) and y_train.shape[1] == 1:
        y_train = y_train.iloc[:, 0]
    if isinstance(y_test, pd.DataFrame) and y_test.shape[1] == 1:
        y_test = y_test.iloc[:, 0]
    return X_train, X_test, y_train, y_test

def get_splits_from_source(test_size=0.2, random_state=42, stratify=True):

    cached = load_splits_if_exist()
    if cached is not None:
        return cached

    diabetes_url = os.getenv("DIABETES_URL")
    target_col = os.getenv("TARGET_COL", "Outcome")

    if diabetes_url:
        X, y = fetch_diabetes_from_url(diabetes_url)
    else:
        table = os.getenv("DIABETES_TABLE", "diabetes")
        engine = db_connect()
        X, y = fetch_diabetes_from_db(engine, table_name=table, target_col=target_col)

    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )
    save_splits(X_train, X_test, y_train, y_test)
    return X_train, X_test, y_train, y_test

def evaluate_classifier(clf, X_test, y_test, label="model") -> Dict[str, Any]:
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    try:
        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_test)[:, 1]
        elif hasattr(clf, "decision_function"):
            scores = clf.decision_function(X_test)
            y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        else:
            y_prob = None
        roc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    except Exception:
        roc = None

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()
    return {"label": label, "accuracy": acc, "roc_auc": roc, "report": report, "confusion_matrix": cm}

def save_json(d: Dict[str, Any], path: Path):
    with open(path, "w") as f:
        json.dump(d, f, indent=2)

def plot_acc_curve(results, title, outpath):
    xs = [r[0] for r in results]
    ys = [r[1] for r in results]
    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xlabel("n_estimators")
    plt.ylabel("CV Accuracy")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()
