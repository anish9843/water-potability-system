import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config


def apply_valid_ranges(X):
    X = pd.DataFrame(X, columns=config.FEATURES).copy()
    for column, (low, high) in config.VALID_RANGES.items():
        X.loc[(X[column] < low) | (X[column] > high), column] = np.nan
    return X


def preprocessing_steps(imputer=None):
    return [
        ("clean", FunctionTransformer(apply_valid_ranges)),
        ("scaler", StandardScaler()),
        ("imputer", imputer or KNNImputer(n_neighbors=config.KNN_IMPUTER_NEIGHBORS)),
    ]


def smote_step(k_neighbors=None, sampling_strategy=1.0):
    return ("smote", SMOTE(k_neighbors=k_neighbors or config.SMOTE_K_NEIGHBORS,
                           sampling_strategy=sampling_strategy,
                           random_state=config.RANDOM_STATE))


def build_pipeline(model, use_smote=True, imputer=None):
    steps = preprocessing_steps(imputer)
    if use_smote:
        steps.append(smote_step())
    steps.append(("model", model))
    return Pipeline(steps)
