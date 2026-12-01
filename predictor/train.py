"""Train, compare and evaluate failure-prediction models.

Usage:
    python -m predictor.train            # full run (about 1-2 minutes)
    python -m predictor.train --quick    # smaller models, for smoke tests

What it does:
1. Holds out 20% of the data as a test set (stratified - failures are rare).
2. Compares 3 model families x 2 feature sets with 5-fold cross-validation,
   ranked by PR-AUC (average precision), which is the honest metric when
   only ~3% of rows are failures.
3. Tunes the alert threshold on out-of-fold predictions to maximise F2
   (recall counts twice as much as precision: a missed breakdown costs far
   more than an unnecessary inspection).
4. Refits the winner on the full training set, evaluates once on the test
   set, and saves the model plus a report to reports/.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from predictor import config as C
from predictor.data import feature_columns, load_raw, split_features_target

MODEL_NAMES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


def build_pipeline(model_name: str, use_engineered: bool, quick: bool = False) -> Pipeline:
    numeric, categorical = feature_columns(use_engineered)
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=60 if quick else 300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=C.RANDOM_STATE,
        )
    elif model_name == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(
            max_iter=60 if quick else 300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=C.RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("preprocess", preprocess), ("model", model)])


def tune_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0) -> float:
    """Pick the probability cut-off that maximises F-beta on out-of-fold predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    denom = beta**2 * precision + recall
    fbeta = np.divide((1 + beta**2) * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(fbeta))])


def classification_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "f2": round(fbeta_score(y_true, pred, beta=2, zero_division=0), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(
    data_path: Path = C.DATA_PATH,
    model_path: Path = C.MODEL_PATH,
    reports_dir: Path = C.REPORTS_DIR,
    quick: bool = False,
    make_figures: bool = True,
) -> dict:
    model_path, reports_dir = Path(model_path), Path(reports_dir)
    df = load_raw(data_path)
    print(f"[train] {len(df):,} rows, failure rate {df[C.TARGET].mean():.2%}")

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df[C.TARGET], random_state=C.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=C.RANDOM_STATE)

    # 1) Model comparison with cross-validation --------------------------------
    comparison = []
    for use_eng in (False, True):
        X_tr, y_tr = split_features_target(train_df, use_eng)
        for name in MODEL_NAMES:
            scores = cross_validate(
                build_pipeline(name, use_eng, quick),
                X_tr,
                y_tr,
                cv=cv,
                scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            )
            row = {
                "model": name,
                "features": "sensors + engineered" if use_eng else "sensors only",
                "use_engineered": use_eng,
                "cv_pr_auc": round(float(scores["test_pr_auc"].mean()), 4),
                "cv_pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
                "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            }
            comparison.append(row)
            print(
                f"[train] {name:<24} {row['features']:<22} "
                f"PR-AUC {row['cv_pr_auc']:.3f} ± {row['cv_pr_auc_std']:.3f}  "
                f"ROC-AUC {row['cv_roc_auc']:.3f}"
            )

    best = max(comparison, key=lambda r: r["cv_pr_auc"])
    print(f"[train] best: {best['model']} with {best['features']}")

    # 2) Threshold tuning on out-of-fold predictions ---------------------------
    X_tr, y_tr = split_features_target(train_df, best["use_engineered"])
    X_te, y_te = split_features_target(test_df, best["use_engineered"])
    pipeline = build_pipeline(best["model"], best["use_engineered"], quick)
    oof = cross_val_predict(pipeline, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold = tune_threshold(y_tr.to_numpy(), oof)

    # 3) Final fit + single evaluation on the untouched test set ---------------
    pipeline.fit(X_tr, y_tr)
    proba = pipeline.predict_proba(X_te)[:, 1]

    test_metrics = {
        "roc_auc": round(roc_auc_score(y_te, proba), 4),
        "pr_auc": round(average_precision_score(y_te, proba), 4),
        "base_rate": round(float(y_te.mean()), 4),
        "tuned": classification_metrics(y_te, proba, threshold),
        "default_0_5": classification_metrics(y_te, proba, 0.5),
    }

    # Which failure types does the model catch? (flags used for analysis only)
    pred = proba >= threshold
    by_mode = {}
    for mode in C.FAILURE_MODES:
        if mode in test_df.columns:
            mask = test_df[mode].to_numpy() == 1
            if mask.sum():
                by_mode[mode] = {
                    "name": C.FAILURE_MODE_NAMES[mode],
                    "n_test": int(mask.sum()),
                    "recall": round(float(pred[mask].mean()), 4),
                }
    test_metrics["recall_by_failure_mode"] = by_mode

    # Permutation importance: how much does PR-AUC drop if a column is shuffled?
    imp = permutation_importance(
        pipeline,
        X_te,
        y_te,
        scoring="average_precision",
        n_repeats=3 if quick else 10,
        random_state=C.RANDOM_STATE,
        n_jobs=-1,
    )
    importance = (
        pd.DataFrame(
            {"feature": X_te.columns, "importance": imp.importances_mean, "std": imp.importances_std}
        )
        .sort_values("importance", ascending=False)
        .round(4)
    )

    numeric, categorical = feature_columns(best["use_engineered"])
    artifact = {
        "pipeline": pipeline,
        "model_name": best["model"],
        "use_engineered": best["use_engineered"],
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "threshold": threshold,
        "warning_threshold": threshold * C.WARNING_FRACTION_OF_THRESHOLD,
        "metrics": test_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    print(f"[train] model saved to {model_path}")

    report = {
        "best": best,
        "model_comparison": comparison,
        "test": test_metrics,
        "feature_importance": importance.to_dict(orient="records"),
        "trained_at": artifact["trained_at"],
        "n_train": artifact["n_train"],
        "n_test": artifact["n_test"],
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (reports_dir / "metrics.md").write_text(render_markdown(report))
    if make_figures:
        save_figures(reports_dir / "figures", y_te.to_numpy(), proba, threshold, importance, comparison)
    print(f"[train] report written to {reports_dir / 'metrics.md'}")
    _print_summary(test_metrics)
    return report


def render_markdown(report: dict) -> str:
    t = report["test"]
    tuned, default = t["tuned"], t["default_0_5"]
    cm = tuned["confusion_matrix"]
    lines = [
        "# Model report",
        "",
        f"Trained {report['trained_at']} on {report['n_train']:,} rows, "
        f"evaluated on {report['n_test']:,} held-out rows "
        f"(failure rate {t['base_rate']:.2%}).",
        "",
        "## Model comparison (5-fold CV on the training set)",
        "",
        "| Model | Features | PR-AUC | ROC-AUC |",
        "|---|---|---|---|",
    ]
    for r in sorted(report["model_comparison"], key=lambda r: -r["cv_pr_auc"]):
        lines.append(
            f"| {r['model']} | {r['features']} | {r['cv_pr_auc']:.3f} ± {r['cv_pr_auc_std']:.3f} "
            f"| {r['cv_roc_auc']:.3f} |"
        )
    lines += [
        "",
        f"**Selected:** {report['best']['model']} ({report['best']['features']})",
        "",
        "## Test-set results",
        "",
        f"- PR-AUC: **{t['pr_auc']:.3f}** (a random model would score ≈ {t['base_rate']:.3f})",
        f"- ROC-AUC: **{t['roc_auc']:.3f}**",
        "",
        "| Threshold | Precision | Recall | F1 | F2 |",
        "|---|---|---|---|---|",
        f"| tuned ({tuned['threshold']:.3f}) | {tuned['precision']:.3f} | {tuned['recall']:.3f} "
        f"| {tuned['f1']:.3f} | {tuned['f2']:.3f} |",
        f"| default (0.5) | {default['precision']:.3f} | {default['recall']:.3f} "
        f"| {default['f1']:.3f} | {default['f2']:.3f} |",
        "",
        f"Confusion matrix at the tuned threshold: {cm['tp']} failures caught, "
        f"{cm['fn']} missed, {cm['fp']} false alarms, {cm['tn']} correct all-clears.",
        "",
        "## Recall by failure mode",
        "",
        "| Mode | Test cases | Caught |",
        "|---|---|---|",
    ]
    for mode, v in t["recall_by_failure_mode"].items():
        lines.append(f"| {mode} – {v['name']} | {v['n_test']} | {v['recall']:.0%} |")
    lines += [
        "",
        "Random failures (RNF) are random by design, so no model can predict them.",
        "",
        "## Permutation feature importance (drop in PR-AUC)",
        "",
        "| Feature | Importance |",
        "|---|---|",
    ]
    for r in report["feature_importance"]:
        lines.append(f"| {r['feature']} | {r['importance']:.3f} ± {r['std']:.3f} |")
    lines += ["", "Figures: see `reports/figures/`.", ""]
    return "\n".join(lines)


def save_figures(out_dir: Path, y_true, proba, threshold, importance, comparison) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    ink, accent, grid = "#3a3a3a", "#2a6fdb", "#e7e7e7"
    plt.rcParams.update(
        {
            "axes.edgecolor": "#c2c2c2",
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": grid,
            "font.size": 10,
        }
    )

    # Precision-recall curve with the operating point
    precision, recall, thr = precision_recall_curve(y_true, proba)
    idx = int(np.argmin(np.abs(thr - threshold)))
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(recall, precision, color=accent, lw=2)
    ax.scatter([recall[idx]], [precision[idx]], s=60, color="#dc3c3d", zorder=3)
    ax.annotate(
        f"alert threshold {threshold:.2f}",
        (recall[idx], precision[idx]),
        xytext=(-10, -22),
        textcoords="offset points",
        ha="right",
        color=ink,
    )
    ax.axhline(y_true.mean(), color="#9a9a9a", ls="--", lw=1)
    ax.set(
        xlabel="Recall (failures caught)",
        ylabel="Precision (alerts that were real)",
        title="Precision-recall curve (test set)",
        xlim=(0, 1.02),
        ylim=(0, 1.02),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall.png", dpi=150)
    plt.close(fig)

    # Confusion matrix
    cm = confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else ink, fontsize=13
        )
    ax.set_xticks([0, 1], ["No failure", "Failure"])
    ax.set_yticks([0, 1], ["No failure", "Failure"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Feature importance
    imp = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color=accent, height=0.6)
    ax.set(xlabel="Drop in PR-AUC when shuffled", title="Permutation feature importance")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Model comparison
    comp = pd.DataFrame(comparison)
    labels = comp["model"].str.replace("_", " ") + "\n" + comp["features"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, comp["cv_pr_auc"], xerr=comp["cv_pr_auc_std"], color=accent, height=0.6)
    ax.set(xlabel="Cross-validated PR-AUC", title="Model comparison", xlim=(0, 1))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def _print_summary(m: dict) -> None:
    t = m["tuned"]
    print(
        f"[train] TEST  PR-AUC {m['pr_auc']:.3f} | ROC-AUC {m['roc_auc']:.3f} | "
        f"threshold {t['threshold']:.3f} -> precision {t['precision']:.3f}, "
        f"recall {t['recall']:.3f}, F2 {t['f2']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=C.DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=C.MODEL_PATH)
    parser.add_argument("--reports", type=Path, default=C.REPORTS_DIR)
    parser.add_argument("--quick", action="store_true", help="smaller models, fewer folds")
    parser.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")
    args = parser.parse_args()
    train(args.data, args.model_out, args.reports, quick=args.quick, make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
