import csv
import io
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from sklearn.metrics import accuracy_score, roc_auc_score
from werkzeug.exceptions import HTTPException

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import config
from predict import load_artifacts, parse_inputs, predict
from reference import compare
import history

app = Flask(__name__)
app.json.sort_keys = False
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
JSON_LIMIT = 16 * 1024
BATCH_LIMIT = 5000
log = logging.getLogger("water")

load_artifacts()
history.init()
MODEL_CARD = json.loads(config.MODEL_CARD_PATH.read_text())


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def build_performance():
    model, _, summary = load_artifacts()
    perf = {"model_settings": summary.get("best_params"), "cv": summary.get("cv_best"),
            "cv_baseline": summary.get("cv_baseline"), "learning_curve": summary.get("learning_curve"),
            "calibration_cv": summary.get("calibration"), "uncertain_zone_cv": summary.get("uncertain_zone_cv"),
            "explanation_importance": summary.get("explanation_mean_abs")}
    booster = model.named_steps["model"].get_booster()
    gain = booster.get_score(importance_type="gain")
    names = booster.feature_names or [f"f{i}" for i in range(len(config.FEATURES))]
    mapping = dict(zip(names, config.FEATURES))
    total = sum(gain.values()) or 1
    perf["gain_importance"] = {config.FEATURE_LABELS[mapping[k]][0]: v / total for k, v in gain.items() if k in mapping}
    evaluation = read_json(config.RESULTS_DIR / "evaluation" / "test_metrics.json")
    if evaluation:
        perf["test"] = {k: evaluation.get(k) for k in ["test_metrics", "bootstrap_95ci", "confusion_matrix",
                                                        "uncertain_zone", "calibration", "baseline"]}
    comparison = {}
    for key, folder, name in [("dataset1", "dataset1_water_potability", "Water Potability (main dataset)"),
                              ("dataset2", "dataset2_water_quality", "Water Quality (second dataset)")]:
        data = read_json(config.RESULTS_DIR / "comparison" / folder / "comparison_summary.json")
        if data:
            comparison[key] = {"name": name, "baseline_accuracy": data["baseline_accuracy"],
                               "models": {m: {"cv_roc_auc": v["cv"]["roc_auc"]["mean"], "cv_roc_auc_sd": v["cv"]["roc_auc"]["std"],
                                              "test_roc_auc": v["test"]["roc_auc"], "test_accuracy": v["test"]["accuracy"],
                                              "test_balanced_accuracy": v["test"]["balanced_accuracy"], "test_f1": v["test"]["f1"],
                                              "test_fp": v["test"]["fp"]} for m, v in data["models"].items()}}
    if comparison:
        perf["comparison"] = comparison
    curves = config.RESULTS_DIR / "training" / "loss_curves_by_round.csv"
    if curves.exists():
        df = pd.read_csv(curves)
        perf["loss_curves"] = {c: df[c].round(4).tolist() for c in ["trees", "train_loss", "val_loss", "train_auc", "val_auc"] if c in df}
    return perf


PERFORMANCE = build_performance()


def build_overview():
    card = MODEL_CARD
    info = {"rows": card["data"]["rows"], "train_rows": card["data"]["train_rows"], "test_rows": card["data"]["test_rows"],
            "potable_share": card["data"]["potable_share"], "features": card["features"]}
    if config.DATA_PATH.exists():
        df = pd.read_csv(config.DATA_PATH)
        info["class_counts"] = {"Non-Potable": int((df[config.TARGET] == 0).sum()), "Potable": int((df[config.TARGET] == 1).sum())}
        info["missing"] = {config.FEATURE_LABELS[f][0]: int(df[f].isna().sum()) for f in config.FEATURES}
        info["rows_with_gap"] = int(df[config.FEATURES].isna().any(axis=1).sum())
        info["duplicates"] = int(df.duplicated().sum())
    else:
        potable = round(card["data"]["rows"] * card["data"]["potable_share"])
        info["class_counts"] = {"Non-Potable": card["data"]["rows"] - potable, "Potable": potable}
    return info


OVERVIEW = build_overview()


def json_body():
    if request.content_length and request.content_length > JSON_LIMIT:
        return None, error("Request is too large.", 413)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, error("Send the nine measurements as a JSON object.", 400)
    return data, None


def limits_broken(checks):
    return sum(c["status"] in ("above", "below") for c in checks)


def error(message, status, details=None):
    body = {"ok": False, "error": message}
    if details:
        body["errors"] = details
    return jsonify(body), status


@app.get("/")
def index():
    if (Path(app.root_path) / app.template_folder / "index.html").exists():
        return render_template("index.html")
    return "Water Potability Screening API is running. The web page is added in Step 10."


@app.get("/classic")
def classic():
    return render_template("classic.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "model_version": MODEL_CARD["version"]})


@app.get("/api/model-info")
def model_info():
    keys = ["name", "version", "features", "model_settings", "cv_results", "test_results", "test_95ci",
            "baseline_accuracy", "decision_threshold", "uncertain_zone", "intended_use", "limitations"]
    return jsonify({k: MODEL_CARD[k] for k in keys})


@app.post("/api/predict")
def api_predict():
    data, problem = json_body()
    if problem:
        return problem
    unknown = sorted(set(data) - set(config.FEATURES))
    if unknown:
        return error("Unknown fields: " + ", ".join(unknown) + ".", 400)
    result = predict(data)
    if not result["ok"]:
        return error("Some values are not valid.", 400, result["errors"])
    return jsonify(result)


@app.post("/api/reference")
def api_reference():
    data, problem = json_body()
    if problem:
        return problem
    unknown = sorted(set(data) - set(config.FEATURES))
    if unknown:
        return error("Unknown fields: " + ", ".join(unknown) + ".", 400)
    row, errors, _, _ = parse_inputs(data)
    if errors:
        return error("Some values are not valid.", 400, errors)
    return jsonify({"ok": True, "checks": compare(row)})


@app.post("/api/check")
def api_check():
    data, problem = json_body()
    if problem:
        return problem
    save = bool(data.pop("save", True))
    label = data.pop("label", None)
    unknown = sorted(set(data) - set(config.FEATURES))
    if unknown:
        return error("Unknown fields: " + ", ".join(unknown) + ".", 400)
    result = predict(data)
    if not result["ok"]:
        return error("Some values are not valid.", 400, result["errors"])
    row, _, _, _ = parse_inputs(data)
    checks = compare(row)
    result["reference"] = checks
    if save:
        inputs = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        result["history_id"] = history.add(inputs, result, limits_broken(checks), "form", label if isinstance(label, str) else None)
    return jsonify(result)


@app.get("/api/history")
def api_history():
    limit = min(max(request.args.get("limit", 500, type=int), 1), 5000)
    return jsonify({"ok": True, "summary": history.summary(), "items": history.recent(limit)})


@app.delete("/api/history/<int:check_id>")
def api_history_delete(check_id):
    if not history.delete(check_id):
        return error("That history entry does not exist.", 404)
    return jsonify({"ok": True})


@app.delete("/api/history")
def api_history_clear():
    return jsonify({"ok": True, "deleted": history.clear()})


@app.get("/api/history.csv")
def api_history_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["id", "created_at", "source", "label"] + config.FEATURES +
                    ["decision", "lean", "probability_potable", "raw_score", "warnings", "reference_limits_broken", "top_factor"])
    for item in reversed(history.recent(100000)):
        writer.writerow([item["id"], item["created_at"], item["source"], item["label"] or ""] +
                        ["" if item["inputs"].get(f) is None else item["inputs"][f] for f in config.FEATURES] +
                        [item["decision"], item["lean"], item["probability"], item["raw_score"], item["warnings"],
                         item["limits_broken"], item["top_factor"] or ""])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=water_check_history.csv"})


@app.get("/api/batch/template.csv")
def api_batch_template():
    rows = [config.FEATURES, [7.04, 196.93, 20866.34, 7.12, 333.07, 424.94, 14.21, 66.57, 3.97],
            [3.0, 196.93, 20866.34, 7.12, "", 424.94, 14.21, 66.57, 3.97]]
    text = "\n".join(",".join(str(v) for v in r) for r in rows) + "\n"
    return Response(text, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=batch_template.csv"})


@app.post("/api/batch")
def api_batch():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return error("Choose a CSV file to upload.", 400)
    try:
        frame = pd.read_csv(upload, dtype=str, keep_default_na=False)
    except Exception:
        return error("The file could not be read as CSV.", 400)
    lookup = {c.strip().lower(): c for c in frame.columns}
    missing = [f for f in config.FEATURES if f.lower() not in lookup]
    if missing:
        return error("The CSV is missing these columns: " + ", ".join(missing) + ".", 400)
    if len(frame) == 0:
        return error("The CSV has no data rows.", 400)
    if len(frame) > BATCH_LIMIT:
        return error(f"At most {BATCH_LIMIT} rows can be checked at once.", 400)
    save = request.form.get("save") == "1"
    label_col = lookup.get(config.TARGET.lower())
    rows, probs, truth = [], [], []
    for i, record in frame.iterrows():
        values = {f: record[lookup[f.lower()]] for f in config.FEATURES}
        out = predict(values)
        entry = {"row": int(i) + 2, "inputs": values}
        if not out["ok"]:
            entry.update({"ok": False, "errors": out["errors"]})
        else:
            parsed, _, _, _ = parse_inputs(values)
            checks = compare(parsed)
            entry.update({"ok": True, "decision": out["decision"], "lean": out["lean"],
                          "probability_potable": out["probability_potable"], "raw_score": out["raw_score"],
                          "warnings": out["warnings"], "limits_broken": limits_broken(checks),
                          "top_factor": f"{out['factors'][0]['label']} → {out['factors'][0]['direction']}"})
            if save:
                inputs = {k: (None if pd.isna(v) else v) for k, v in parsed.items()}
                history.add(inputs, out, entry["limits_broken"], "batch", upload.filename)
            if label_col is not None and record[label_col].strip() in ("0", "1"):
                truth.append(int(record[label_col].strip()))
                probs.append(out["raw_score"])
                entry["actual"] = truth[-1]
        rows.append(entry)
    valid = [r for r in rows if r["ok"]]
    counts = {k: sum(r["decision"] == k for r in valid) for k in ["Potable", "Non-Potable", "Uncertain"]}
    scored = None
    if len(truth) >= 2 and len(set(truth)) == 2:
        p = np.array(probs)
        scored = {"rows_with_label": len(truth), "roc_auc": float(roc_auc_score(truth, p)),
                  "accuracy": float(accuracy_score(truth, (p >= config.DECISION_THRESHOLD).astype(int)))}
    return jsonify({"ok": True, "file": upload.filename, "rows": len(rows), "valid": len(valid),
                    "rejected": len(rows) - len(valid), "counts": counts, "scored": scored, "saved": save,
                    "results": rows})


@app.get("/api/overview")
def api_overview():
    return jsonify({"ok": True, **OVERVIEW, "history": history.summary(), "recent": history.recent(5)})


@app.get("/api/performance")
def api_performance():
    return jsonify({"ok": True, **PERFORMANCE})


@app.errorhandler(404)
def not_found(_):
    return error("Not found.", 404)


@app.errorhandler(405)
def wrong_method(_):
    return error("Method not allowed.", 405)


@app.errorhandler(413)
def too_large(_):
    return error("Request is too large.", 413)


@app.errorhandler(Exception)
def unexpected(exc):
    if isinstance(exc, HTTPException):
        return error(exc.description, exc.code)
    log.exception("Unexpected error")
    return error("Something went wrong on the server. Please try again.", 500)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
