import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

import config
from data import load_data, load_split
from preprocessing import apply_valid_ranges

SYNTHETIC_DIR = config.PROJECT_ROOT / "data" / "synthetic"
SYNTHETIC_PATH = SYNTHETIC_DIR / "water_potability_synthetic.csv"
REPORT_PATH = SYNTHETIC_DIR / "synthetic_report.json"


class GaussianCopula:
    def fit(self, X):
        X = pd.DataFrame(X, columns=config.FEATURES)
        self.sorted_ = {f: np.sort(X[f].dropna().to_numpy()) for f in config.FEATURES}
        self.missing_rate_ = X.isna().mean().to_dict()
        z = pd.DataFrame({f: self._to_normal(X[f]) for f in config.FEATURES})
        corr = z.corr(min_periods=30).fillna(0).to_numpy()
        np.fill_diagonal(corr, 1.0)
        values, vectors = np.linalg.eigh(corr)
        corr = vectors @ np.diag(np.clip(values, 1e-6, None)) @ vectors.T
        scale = np.sqrt(np.diag(corr))
        self.corr_ = corr / np.outer(scale, scale)
        return self

    def _to_normal(self, column):
        ranks = column.rank(method="average")
        n = column.notna().sum()
        return pd.Series(stats.norm.ppf(ranks / (n + 1)), index=column.index)

    def sample(self, n, rng, keep_missing=True):
        z = rng.multivariate_normal(np.zeros(len(config.FEATURES)), self.corr_, size=n)
        u = stats.norm.cdf(z)
        data = {}
        for i, f in enumerate(config.FEATURES):
            observed = self.sorted_[f]
            positions = u[:, i] * (len(observed) - 1)
            data[f] = np.interp(positions, np.arange(len(observed)), observed)
        frame = pd.DataFrame(data)
        if keep_missing:
            for f, rate in self.missing_rate_.items():
                frame.loc[rng.random(n) < rate, f] = np.nan
        return frame


def make_synthetic(X, y, n_rows, seed=config.RANDOM_STATE, keep_missing=True):
    rng = np.random.default_rng(seed)
    shares = y.value_counts(normalize=True).sort_index()
    counts = np.round(shares * n_rows).astype(int)
    counts.iloc[-1] = n_rows - counts.iloc[:-1].sum()
    parts = []
    for label, count in counts.items():
        model = GaussianCopula().fit(X[y == label])
        part = model.sample(int(count), rng, keep_missing)
        part[config.TARGET] = int(label)
        parts.append(part)
    synthetic = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    synthetic["is_synthetic"] = 1
    return synthetic


def quality_report(real_X, real_y, synthetic):
    rows = {}
    for f in config.FEATURES:
        real = real_X[f].dropna()
        fake = synthetic[f].dropna()
        rows[f] = {
            "real_mean": round(float(real.mean()), 3), "synthetic_mean": round(float(fake.mean()), 3),
            "real_std": round(float(real.std()), 3), "synthetic_std": round(float(fake.std()), 3),
            "real_missing": round(float(real_X[f].isna().mean()), 3),
            "synthetic_missing": round(float(synthetic[f].isna().mean()), 3),
            "ks_statistic": round(float(stats.ks_2samp(real, fake).statistic), 4),
        }
    real_corr = real_X.corr().to_numpy()
    fake_corr = synthetic[config.FEATURES].corr().to_numpy()
    exact = synthetic[config.FEATURES].dropna().round(6).merge(real_X.dropna().round(6), how="inner").shape[0]
    return {
        "rows_real": int(len(real_X)), "rows_synthetic": int(len(synthetic)),
        "potable_share_real": round(float(real_y.mean()), 4),
        "potable_share_synthetic": round(float(synthetic[config.TARGET].mean()), 4),
        "max_correlation_difference": round(float(np.abs(real_corr - fake_corr).max()), 4),
        "exact_copies_of_real_rows": int(exact),
        "features": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    X, y = load_data()
    X_train, _, y_train, _ = load_split(X, y)
    X_train = apply_valid_ranges(X_train)
    synthetic = make_synthetic(X_train, y_train, args.rows, args.seed, keep_missing=not args.complete)
    report = quality_report(X_train, y_train, synthetic)
    report.update({"seed": args.seed, "source": "training split only (test rows never used)", "method": "Gaussian copula per class"})
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    synthetic.to_csv(SYNTHETIC_PATH, index=False)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "features"}, indent=2))
    print(pd.DataFrame(report["features"]).T.to_string())
    print(f"Saved {SYNTHETIC_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
