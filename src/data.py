import json

import pandas as pd
from sklearn.model_selection import train_test_split

import config

SPLIT_PATH = config.MODELS_DIR / "split_indices.json"


def load_data():
    df = pd.read_csv(config.DATA_PATH)
    assert list(df.columns) == config.FEATURES + [config.TARGET]
    return df[config.FEATURES], df[config.TARGET]


def make_split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps({
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "train_index": X_train.index.tolist(),
        "test_index": X_test.index.tolist(),
    }))
    return X_train, X_test, y_train, y_test


def load_split(X, y):
    split = json.loads(SPLIT_PATH.read_text())
    train_idx, test_idx = split["train_index"], split["test_index"]
    assert not set(train_idx) & set(test_idx)
    return X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]
