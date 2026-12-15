import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             make_scorer, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from model import PARAM_GRID, build_xgb
from preprocessing import smote_step

MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "XGBoost"]
COLORS = {"Logistic Regression": "#8c6bb1", "Decision Tree": "#e0a030", "Random Forest": "#3a9e6e",
          "SVM (RBF)": "#d1495b", "XGBoost": "#2a78d6"}
METRICS = ["roc_auc", "accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1"]
METRIC_LABELS = {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
                 "precision": "Precision", "recall": "Recall", "specificity": "Specificity", "f1": "F1"}
SCORING = {"roc_auc": "roc_auc", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
           "precision": make_scorer(precision_score, zero_division=0), "recall": "recall",
           "specificity": make_scorer(recall_score, pos_label=0), "f1": "f1"}

GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree": {"model__max_depth": [3, 5, 7, 10, None], "model__min_samples_leaf": [1, 5, 20],
                      "model__criterion": ["gini", "entropy"]},
    "Random Forest": {"model__n_estimators": [200, 500], "model__max_depth": [None, 10, 20],
                      "model__min_samples_leaf": [1, 5], "model__max_features": ["sqrt", 0.5]},
    "SVM (RBF)": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
    "XGBoost": PARAM_GRID,
}


def build_estimator(name):
    rs = config.RANDOM_STATE
    return {
        "Logistic Regression": lambda: LogisticRegression(max_iter=5000, random_state=rs),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=rs),
        "Random Forest": lambda: RandomForestClassifier(random_state=rs, n_jobs=1),
        "SVM (RBF)": lambda: SVC(kernel="rbf", probability=True, random_state=rs),
        "XGBoost": lambda: build_xgb(),
    }[name]()


def make_pipeline(name, preprocessing):
    return Pipeline(preprocessing() + [smote_step(), ("model", build_estimator(name))])


def tune_all(X, y, preprocessing, fixed_xgb_params=None, models=MODEL_ORDER):
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    results = {}
    for name in models:
        grid = GRIDS[name]
        if name == "XGBoost" and fixed_xgb_params:
            grid = {f"model__{k}": [v] for k, v in fixed_xgb_params.items()}
        search = GridSearchCV(make_pipeline(name, preprocessing), grid, scoring=SCORING, refit="roc_auc", cv=cv,
                              n_jobs=-1, return_train_score=True)
        start = time.time()
        search.fit(X, y)
        elapsed = time.time() - start
        i = search.best_index_
        cvr = search.cv_results_
        results[name] = {
            "estimator": search.best_estimator_,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "combinations": int(len(cvr["params"])),
            "search_seconds": round(elapsed, 1),
            "cv": {m: {"mean": float(cvr[f"mean_test_{m}"][i]), "std": float(cvr[f"std_test_{m}"][i])} for m in METRICS},
            "cv_train_roc_auc": float(cvr["mean_train_roc_auc"][i]),
            "fold_roc_auc": [float(cvr[f"split{k}_test_roc_auc"][i]) for k in range(config.CV_FOLDS)],
        }
        print(f"{name:<20s} {results[name]['combinations']:>4d} combinations  CV ROC-AUC "
              f"{results[name]['cv']['roc_auc']['mean']:.3f} ± {results[name]['cv']['roc_auc']['std']:.3f}  "
              f"({elapsed:.0f}s)", flush=True)
    return results


def test_metrics(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y_true, prob), "accuracy": accuracy_score(y_true, pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0), "recall": recall_score(y_true, pred),
            "specificity": tn / (tn + fp), "f1": f1_score(y_true, pred, zero_division=0),
            "brier": brier_score_loss(y_true, prob), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate_on_test(results, X_test, y_test, estimators=None):
    y_true = np.asarray(y_test)
    for name, r in results.items():
        model = (estimators or {}).get(name, r["estimator"])
        start = time.time()
        prob = model.predict_proba(X_test)[:, 1]
        r["predict_ms_per_row"] = 1000 * (time.time() - start) / len(X_test)
        r["test_prob"] = prob
        r["test"] = test_metrics(y_true, prob)
    return y_true


def paired_bootstrap(y_true, results, reference="XGBoost", n=2000):
    rng = np.random.default_rng(config.RANDOM_STATE)
    ref = results[reference]["test_prob"]
    out = {}
    for name, r in results.items():
        if name == reference:
            continue
        diffs = []
        for _ in range(n):
            i = rng.integers(0, len(y_true), len(y_true))
            if y_true[i].min() == y_true[i].max():
                continue
            diffs.append(roc_auc_score(y_true[i], ref[i]) - roc_auc_score(y_true[i], r["test_prob"][i]))
        diffs = np.array(diffs)
        out[name] = {"xgb_minus_model": float(np.mean(diffs)), "ci_low": float(np.percentile(diffs, 2.5)),
                     "ci_high": float(np.percentile(diffs, 97.5)), "share_xgb_better": float((diffs > 0).mean())}
    return out


def summary_tables(results, baseline_accuracy):
    cv = pd.DataFrame({n: {METRIC_LABELS[m]: f"{r['cv'][m]['mean']:.3f} ± {r['cv'][m]['std']:.3f}" for m in METRICS}
                       for n, r in results.items()}).T
    cv["Train ROC-AUC"] = [f"{r['cv_train_roc_auc']:.3f}" for r in results.values()]
    cv["Combinations"] = [r["combinations"] for r in results.values()]
    test = pd.DataFrame({n: {**{METRIC_LABELS[m]: r["test"][m] for m in METRICS}, "Brier": r["test"]["brier"],
                             "FP (unsafe called safe)": r["test"]["fp"]} for n, r in results.items()}).T
    test.loc["Baseline (always majority)"] = {**{METRIC_LABELS[m]: np.nan for m in METRICS},
                                              "Accuracy": baseline_accuracy, "ROC-AUC": 0.5}
    params = pd.DataFrame({n: {"Best settings": json.dumps(r["best_params"], default=str),
                               "Search time (s)": r["search_seconds"],
                               "Predict (ms/row)": round(r.get("predict_ms_per_row", np.nan), 3)}
                           for n, r in results.items()}).T
    return cv, test, params


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def make_figures(results, y_true, out_dir, tag, title, baseline_accuracy, bootstrap=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in MODEL_ORDER if n in results]
    colors = [COLORS[n] for n in names]
    figures = []

    fig, ax = plt.subplots(figsize=(7.5, 4))
    means = [results[n]["cv"]["roc_auc"]["mean"] for n in names]
    stds = [results[n]["cv"]["roc_auc"]["std"] for n in names]
    ax.bar(names, means, yerr=stds, capsize=5, color=colors, width=0.6)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.005, f"{m:.3f}", ha="center", fontsize=9)
    ax.axhline(0.5, color="#898781", linestyle="--", linewidth=1)
    ax.text(len(names) - 0.55, 0.505, "random guess 0.50", ha="right", va="bottom", fontsize=8, color="#52514e")
    ax.set_ylim(min(0.45, min(means) - 0.05), min(1.04, max(means) + max(stds) + 0.06))
    ax.set_ylabel("ROC-AUC (5-fold CV, mean ± SD)")
    ax.set_title(f"Cross-validated ROC-AUC by algorithm — {title}")
    plt.setp(ax.get_xticklabels(), rotation=12)
    figures.append(f"{tag}_01_cv_roc_auc")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(10, 4.3))
    width = 0.8 / len(names)
    x = np.arange(len(METRICS))
    for i, n in enumerate(names):
        ax.bar(x + i * width - 0.4 + width / 2, [results[n]["cv"][m]["mean"] for m in METRICS], width,
               yerr=[results[n]["cv"][m]["std"] for m in METRICS], capsize=2, color=COLORS[n], label=n)
    ax.set_xticks(x, [METRIC_LABELS[m] for m in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (5-fold CV)")
    ax.set_title(f"All cross-validated metrics by algorithm — {title}")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    figures.append(f"{tag}_02_cv_all_metrics")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.boxplot([results[n]["fold_roc_auc"] for n in names], widths=0.5, medianprops={"color": "#0b0b0b"})
    for i, n in enumerate(names, 1):
        ax.scatter(np.full(config.CV_FOLDS, i) + np.linspace(-0.08, 0.08, config.CV_FOLDS),
                   results[n]["fold_roc_auc"], color=COLORS[n], zorder=3, s=22)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=12)
    ax.set_ylabel("ROC-AUC on each validation fold")
    ax.set_title(f"Stability across the 5 CV folds — {title}")
    figures.append(f"{tag}_03_cv_fold_boxplot")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(7.5, 4))
    train = [results[n]["cv_train_roc_auc"] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.18, train, 0.36, color="#eb6834", label="Training folds")
    ax.bar(x + 0.18, means, 0.36, color="#2a78d6", label="Validation folds")
    for i in range(len(names)):
        ax.text(i, max(train[i], means[i]) + 0.015, f"gap {train[i] - means[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, names, rotation=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Overfitting check: training vs validation ROC-AUC — {title}")
    ax.legend(frameon=False, loc="lower right")
    figures.append(f"{tag}_04_overfitting_gap")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(10, 4.3))
    x = np.arange(len(METRICS))
    for i, n in enumerate(names):
        ax.bar(x + i * width - 0.4 + width / 2, [results[n]["test"][m] for m in METRICS], width, color=COLORS[n], label=n)
    ax.axhline(baseline_accuracy, color="#898781", linestyle=":", linewidth=1.2)
    ax.text(len(METRICS) - 0.5, baseline_accuracy + 0.01, f"baseline accuracy {baseline_accuracy:.2f}", ha="right",
            fontsize=8, color="#52514e")
    ax.set_xticks(x, [METRIC_LABELS[m] for m in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on the held-out test set")
    ax.set_title(f"Test-set metrics by algorithm (single evaluation) — {title}")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    figures.append(f"{tag}_05_test_all_metrics")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#898781", linewidth=1, label="Random guess (0.500)")
    for n in names:
        fpr, tpr, _ = roc_curve(y_true, results[n]["test_prob"])
        ax.plot(fpr, tpr, color=COLORS[n], linewidth=2.4 if n == "XGBoost" else 1.5,
                label=f"{n} ({results[n]['test']['roc_auc']:.3f})")
    ax.set_xlabel("False positive rate (unsafe called safe)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(f"ROC curves on the test set — {title}")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    figures.append(f"{tag}_06_test_roc_curves")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    prevalence = float(np.mean(y_true))
    ax.axhline(prevalence, color="#898781", linestyle="--", linewidth=1, label=f"No skill ({prevalence:.2f})")
    for n in names:
        p, r, _ = precision_recall_curve(y_true, results[n]["test_prob"])
        ax.plot(r, p, color=COLORS[n], linewidth=2.4 if n == "XGBoost" else 1.5, label=n)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision–recall curves on the test set — {title}")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    figures.append(f"{tag}_07_test_pr_curves")
    save(fig, out_dir, figures[-1])

    fig, axes = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.6))
    for ax, n in zip(axes, names):
        t = results[n]["test"]
        cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() / 2 else "#0b0b0b")
        ax.set_xticks([0, 1], ["Neg", "Pos"])
        ax.set_yticks([0, 1], ["Neg", "Pos"])
        ax.set_xlabel("Predicted")
        ax.set_title(n, fontsize=12, color=COLORS[n], fontweight="bold")
        ax.grid(False)
    axes[0].set_ylabel("Actual")
    fig.suptitle(f"Confusion matrices on the test set — {title} (Pos = potable/safe)", fontsize=13)
    figures.append(f"{tag}_08_test_confusion_matrices")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#898781", linewidth=1, label="Perfect calibration")
    for n in names:
        frac, mean_pred = calibration_curve(y_true, results[n]["test_prob"], n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", color=COLORS[n], markersize=4, linewidth=1.5,
                label=f"{n} (Brier {results[n]['test']['brier']:.3f})")
    ax.set_xlabel("Predicted probability (positive class)")
    ax.set_ylabel("Observed share positive")
    ax.set_title(f"Probability calibration on the test set — {title}")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    figures.append(f"{tag}_09_test_calibration")
    save(fig, out_dir, figures[-1])

    fig, ax = plt.subplots(figsize=(7.5, 4))
    secs = [results[n]["search_seconds"] for n in names]
    ax.bar(names, secs, color=colors, width=0.6)
    for i, (s, n) in enumerate(zip(secs, names)):
        ax.text(i, s, f"{s:.0f}s\n{results[n]['combinations']} combos", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("GridSearchCV time (seconds)")
    ax.set_title(f"Tuning cost by algorithm — {title}")
    ax.set_ylim(0, max(secs) * 1.3)
    plt.setp(ax.get_xticklabels(), rotation=12)
    figures.append(f"{tag}_10_tuning_time")
    save(fig, out_dir, figures[-1])

    heat = pd.DataFrame({n: [results[n]["test"][m] for m in METRICS] for n in names},
                        index=[METRIC_LABELS[m] for m in METRICS]).T
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(heat.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "#0b0b0b")
    ax.set_xticks(range(heat.shape[1]), heat.columns, rotation=15)
    ax.set_yticks(range(heat.shape[0]), heat.index)
    ax.set_title(f"Test-set metric heatmap — {title}")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025)
    figures.append(f"{tag}_11_test_metric_heatmap")
    save(fig, out_dir, figures[-1])

    if bootstrap:
        others = [n for n in names if n in bootstrap]
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        for i, n in enumerate(others):
            b = bootstrap[n]
            ax.errorbar(b["xgb_minus_model"], i, xerr=[[b["xgb_minus_model"] - b["ci_low"]], [b["ci_high"] - b["xgb_minus_model"]]],
                        fmt="o", color=COLORS[n], capsize=5, markersize=7)
        ax.axvline(0, color="#0b0b0b", linewidth=1)
        ax.set_yticks(range(len(others)), [f"XGBoost − {n}" for n in others])
        ax.set_xlabel("Difference in test ROC-AUC (95% bootstrap interval)\n> 0 means XGBoost ranks better")
        ax.set_title(f"Is XGBoost's lead statistically clear? — {title}")
        figures.append(f"{tag}_12_xgb_difference_ci")
        save(fig, out_dir, figures[-1])
    return figures
