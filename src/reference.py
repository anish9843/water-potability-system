import math

import config

WHO = "WHO GDWQ, 4th ed. (2022)"
EPA_SECONDARY = "US EPA secondary standard (40 CFR 143.3)"
EPA_PRIMARY = "US EPA primary standard (NPDWR)"

REFERENCE_LIMITS = {
    "ph": {"low": 6.5, "high": 8.5, "source": EPA_SECONDARY,
           "basis": "Aesthetic and corrosion range; WHO sets no health-based guideline value for pH."},
    "Hardness": {"low": None, "high": None, "source": None,
                 "basis": "No health-based limit from WHO or US EPA."},
    "Solids": {"low": None, "high": 500, "source": EPA_SECONDARY,
               "basis": "Taste and scaling (aesthetic) limit; WHO sets no health-based guideline value."},
    "Chloramines": {"low": None, "high": 3.0, "source": WHO,
                    "basis": "WHO guideline value for monochloramine. US EPA maximum residual level is 4 mg/L."},
    "Sulfate": {"low": None, "high": 250, "source": EPA_SECONDARY,
                "basis": "Taste (aesthetic) limit; WHO sets no health-based guideline value."},
    "Conductivity": {"low": None, "high": None, "source": None,
                     "basis": "No drinking-water limit from WHO or US EPA."},
    "Organic_carbon": {"low": None, "high": None, "source": None,
                       "basis": "No numeric drinking-water limit from WHO or US EPA."},
    "Trihalomethanes": {"low": None, "high": 80, "source": EPA_PRIMARY,
                        "basis": "Legal maximum for total trihalomethanes (0.080 mg/L)."},
    "Turbidity": {"low": None, "high": 5, "source": WHO,
                  "basis": "Acceptability (appearance) level; WHO notes turbidity is visible from 4 NTU and should ideally be below 1 NTU for disinfection."},
}


def status(value, low, high):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "missing"
    if low is None and high is None:
        return "no_limit"
    if low is not None and value < low:
        return "below"
    if high is not None and value > high:
        return "above"
    return "within"


def compare(row):
    results = []
    for feature in config.FEATURES:
        label, unit = config.FEATURE_LABELS[feature]
        ref = REFERENCE_LIMITS[feature]
        value = row.get(feature)
        value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
        results.append({
            "feature": feature, "label": label, "unit": unit, "value": value,
            "low": ref["low"], "high": ref["high"],
            "status": status(value, ref["low"], ref["high"]),
            "source": ref["source"], "basis": ref["basis"],
        })
    return results
