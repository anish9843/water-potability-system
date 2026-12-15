from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "water_potability.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET = "Potability"
CLASS_NAMES = ["Non-Potable", "Potable"]

FEATURE_LABELS = {
    "ph": ("pH", ""),
    "Hardness": ("Hardness", "mg/L"),
    "Solids": ("Total Dissolved Solids", "ppm"),
    "Chloramines": ("Chloramines", "ppm"),
    "Sulfate": ("Sulfate", "mg/L"),
    "Conductivity": ("Conductivity", "µS/cm"),
    "Organic_carbon": ("Organic Carbon", "ppm"),
    "Trihalomethanes": ("Trihalomethanes", "µg/L"),
    "Turbidity": ("Turbidity", "NTU"),
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

VALID_RANGES = {"ph": (2.0, 12.0)}
KNN_IMPUTER_NEIGHBORS = 5
SMOTE_K_NEIGHBORS = 5

DECISION_THRESHOLD = 0.5
UNCERTAIN_BAND = (0.40, 0.60)

MODEL_PATH = MODELS_DIR / "xgb_pipeline.pkl"
CALIBRATOR_PATH = MODELS_DIR / "probability_calibrator.pkl"
TRAINING_SUMMARY_PATH = MODELS_DIR / "training_summary.json"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
PORTABLE_DIR = MODELS_DIR / "portable"
