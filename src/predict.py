import json
import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

import config
from model import calibrated_probability, explain, load_portable

MAX_MISSING = 3
PH_LIMITS = (0.0, 14.0)


@lru_cache(maxsize=1)
def load_artifacts():
    model = load_portable(config.PORTABLE_DIR) if (config.PORTABLE_DIR / "xgb_model.json").exists() else joblib.load(config.MODEL_PATH)
    calibrator = joblib.load(config.CALIBRATOR_PATH)
    summary = json.loads(config.TRAINING_SUMMARY_PATH.read_text())
    card = json.loads(config.MODEL_CARD_PATH.read_text()) if config.MODEL_CARD_PATH.exists() else {}
    summary["lean_accuracy_cv"] = card.get("uncertain_zone", {}).get("lean_accuracy_cv")
    return model, calibrator, summary


def parse_inputs(values):
    errors, warnings, missing, row = [], [], [], {}
    _, _, summary = load_artifacts()
    ranges = summary["training_feature_ranges"]
    for feature in config.FEATURES:
        label, unit = config.FEATURE_LABELS[feature]
        raw = values.get(feature)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            row[feature] = np.nan
            missing.append(feature)
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{label}: '{raw}' is not a number.")
            continue
        if not math.isfinite(number):
            errors.append(f"{label}: value must be a finite number.")
            continue
        if number < 0:
            errors.append(f"{label}: value cannot be negative.")
            continue
        if feature == "ph" and not PH_LIMITS[0] <= number <= PH_LIMITS[1]:
            errors.append("pH must be between 0 and 14.")
            continue
        low, high = config.VALID_RANGES.get(feature, (None, None))
        if low is not None and not low <= number <= high:
            warnings.append(f"{label} {number:g} is outside {low:g}–{high:g}; it is treated as missing, as in training.")
        else:
            lo, hi = ranges[feature]
            if not lo <= number <= hi:
                warnings.append(f"{label} {number:g} {unit} is outside the training range ({lo:,.1f}–{hi:,.1f}); the prediction is less reliable.")
        row[feature] = number
    if len(missing) > MAX_MISSING:
        errors.append(f"{len(missing)} values are missing; at most {MAX_MISSING} can be left blank.")
    elif missing:
        names = ", ".join(config.FEATURE_LABELS[f][0] for f in missing)
        warnings.append(f"Missing values were estimated from similar samples: {names}.")
    return row, errors, warnings, missing


def top_factors(model, frame, n=4):
    contributions = explain(model, frame).iloc[0]
    order = contributions.abs().sort_values(ascending=False).index[:n]
    factors = []
    for feature in order:
        value = frame.iloc[0][feature]
        low, high = config.VALID_RANGES.get(feature, (-np.inf, np.inf))
        estimated = bool(pd.isna(value) or not low <= value <= high)
        factors.append({
            "feature": feature,
            "label": config.FEATURE_LABELS[feature][0],
            "unit": config.FEATURE_LABELS[feature][1],
            "value": None if pd.isna(value) else float(value),
            "estimated": estimated,
            "contribution": round(float(contributions[feature]), 4),
            "direction": "potable" if contributions[feature] > 0 else "non-potable",
        })
    return factors


def predict(values):
    row, errors, warnings, missing = parse_inputs(values)
    if errors:
        return {"ok": False, "errors": errors}
    model, calibrator, summary = load_artifacts()
    frame = pd.DataFrame([row], columns=config.FEATURES)
    raw = float(model.predict_proba(frame)[0, 1])
    probability = float(calibrated_probability(calibrator, [raw])[0])
    low, high = config.UNCERTAIN_BAND
    lean = "Potable" if raw >= config.DECISION_THRESHOLD else "Non-Potable"
    if low <= raw < high:
        decision = "Uncertain"
        hit_rate = summary.get("lean_accuracy_cv")
        reliability = f"about {hit_rate:.0%} of the time" if hit_rate else "about half the time"
        message = (f"Borderline: the model score {raw:.2f} is inside the uncertain zone "
                   f"({low:.2f}–{high:.2f}), and the calibrated probability of potable is {probability:.0%}. "
                   f"In this zone the model's guesses were right only {reliability}, so it cannot tell either way. "
                   f"Treat the water as unsafe until a laboratory test confirms it.")
    elif lean == "Potable":
        decision = "Potable"
        message = f"Likely potable (probability {probability:.0%}). This is a screening result, not a safety certificate."
    else:
        decision = "Non-Potable"
        message = f"Likely NOT potable (probability of potable {probability:.0%}). Do not drink without treatment or a laboratory test."
    return {
        "ok": True,
        "decision": decision,
        "lean": lean,
        "probability_potable": round(probability, 4),
        "raw_score": round(raw, 4),
        "message": message,
        "factors": top_factors(model, frame),
        "warnings": warnings,
        "missing": missing,
    }
