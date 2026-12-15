import json

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config

DATA2_PATH = config.PROJECT_ROOT / "data" / "water_quality.csv"
SPLIT2_PATH = config.MODELS_DIR / "split_indices_dataset2.json"
TARGET2 = "is_safe"
FEATURES2 = ["aluminium", "ammonia", "arsenic", "barium", "cadmium", "chloramine", "chromium", "copper", "flouride",
             "bacteria", "viruses", "lead", "nitrates", "nitrites", "mercury", "perchlorate", "radium", "selenium",
             "silver", "uranium"]


def load_dataset2():
    raw = pd.read_csv(DATA2_PATH, dtype=str)
    data = raw.apply(pd.to_numeric, errors="coerce")
    report = {"rows_in_file": int(len(raw)),
              "invalid_cells": {c: int((data[c].isna() & raw[c].notna()).sum()) for c in raw.columns if (data[c].isna() & raw[c].notna()).any()}}
    data = data[data[TARGET2].isin([0, 1])].copy()
    data[TARGET2] = data[TARGET2].astype(int)
    report["rows_after_removing_invalid_label"] = int(len(data))
    report["duplicate_rows"] = int(data.duplicated().sum())
    report["missing_values"] = int(data[FEATURES2].isna().sum().sum())
    assert list(data.columns) == FEATURES2 + [TARGET2]
    return data[FEATURES2], data[TARGET2], report


def split_dataset2(X, y):
    if SPLIT2_PATH.exists():
        saved = json.loads(SPLIT2_PATH.read_text())
        train, test = saved["train_index"], saved["test_index"]
    else:
        tr, te = train_test_split(X.index, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
        train, test = [int(i) for i in tr], [int(i) for i in te]
        SPLIT2_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLIT2_PATH.write_text(json.dumps({"random_state": config.RANDOM_STATE, "test_size": config.TEST_SIZE,
                                           "train_index": train, "test_index": test}))
    assert not set(train) & set(test)
    return X.loc[train], X.loc[test], y.loc[train], y.loc[test]


def preprocessing_steps2():
    return [("scaler", StandardScaler()), ("imputer", KNNImputer(n_neighbors=config.KNN_IMPUTER_NEIGHBORS))]
