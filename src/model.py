import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from xgboost import XGBClassifier

import config
from preprocessing import build_pipeline

PARAM_GRID = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [3, 5, 7, 9, 11],
    "model__learning_rate": [0.05, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
    "model__min_child_weight": [1, 5],
}


def build_xgb(**params):
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
        **params,
    )


def build_xgb_pipeline(**params):
    return build_pipeline(build_xgb(**params))


def to_logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(raw_prob, y):
    return LogisticRegression().fit(to_logit(raw_prob), y)


def calibrated_probability(calibrator, raw_prob):
    return calibrator.predict_proba(to_logit(raw_prob))[:, 1]


def decide(raw_prob):
    low, high = config.UNCERTAIN_BAND
    raw_prob = np.asarray(raw_prob)
    labels = np.where(raw_prob >= config.DECISION_THRESHOLD, "Potable", "Non-Potable").astype(object)
    labels[(raw_prob >= low) & (raw_prob < high)] = "Uncertain"
    return labels


def explain(pipeline, X):
    transformed = X
    for name in ("clean", "scaler", "imputer"):
        transformed = pipeline.named_steps[name].transform(transformed)
    booster = pipeline.named_steps["model"].get_booster()
    contributions = booster.predict(xgb.DMatrix(transformed), pred_contribs=True)
    return pd.DataFrame(contributions[:, :-1], columns=config.FEATURES, index=X.index)


def export_portable(pipeline, folder):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump([(name, pipeline.named_steps[name]) for name in ("clean", "scaler", "imputer")], folder / "preprocess.pkl")
    pipeline.named_steps["model"].save_model(folder / "xgb_model.json")


def load_portable(folder):
    from imblearn.pipeline import Pipeline
    from preprocessing import smote_step
    model = build_xgb()
    model.load_model(folder / "xgb_model.json")
    return Pipeline(joblib.load(folder / "preprocess.pkl") + [smote_step(), ("model", model)])
