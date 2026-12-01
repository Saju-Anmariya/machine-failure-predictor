"""Exploratory data analysis: summary statistics and figures.

Usage:
    python -m predictor.eda

Writes reports/eda/eda_summary.md and a few PNG figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from predictor import config as C
from predictor.data import add_features, load_raw


def run(data_path: Path = C.DATA_PATH, out_dir: Path = C.REPORTS_DIR / "eda") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    df = add_features(load_raw(data_path))
    numeric = C.SENSOR_COLUMNS + C.ENGINEERED_COLUMNS
    ok, fail = "#2a6fdb", "#dc3c3d"

    lines = ["# Exploratory data analysis", ""]
    lines += [
        f"- Rows: {len(df):,}",
        f"- Failures: {df[C.TARGET].sum():,} ({df[C.TARGET].mean():.2%}) - heavily imbalanced",
        f"- Missing values: {int(df.isna().sum().sum())}",
        "",
        "## Failure modes",
        "",
        "| Mode | Count |",
        "|---|---|",
    ]
    for mode in C.FAILURE_MODES:
        if mode in df.columns:
            lines.append(f"| {mode} – {C.FAILURE_MODE_NAMES[mode]} | {int(df[mode].sum())} |")

    rate_by_type = df.groupby(C.TYPE)[C.TARGET].agg(["count", "mean"]).reindex(C.MACHINE_TYPES)
    lines += [
        "",
        "## Failure rate by machine quality type",
        "",
        "| Type | Rows | Failure rate |",
        "|---|---|---|",
    ]
    for t, row in rate_by_type.iterrows():
        lines.append(f"| {t} | {int(row['count']):,} | {row['mean']:.2%} |")

    means = df.groupby(C.TARGET)[numeric].mean().T
    means.columns = ["no failure", "failure"]
    lines += [
        "",
        "## Mean sensor values: normal vs failure",
        "",
        "| Feature | No failure | Failure |",
        "|---|---|---|",
    ]
    for feat, row in means.iterrows():
        lines.append(f"| {feat} | {row['no failure']:,.2f} | {row['failure']:,.2f} |")

    lines += [
        "",
        "## Key observations",
        "",
        "- Fill in after looking at the figures (e.g. which features separate failures best).",
        "",
    ]
    (out_dir / "eda_summary.md").write_text("\n".join(lines))

    # Distributions: normal vs failure
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, col in zip(axes.flat, numeric, strict=False):
        ax.hist(
            df.loc[df[C.TARGET] == 0, col], bins=40, density=True, alpha=0.55, color=ok, label="no failure"
        )
        ax.hist(
            df.loc[df[C.TARGET] == 1, col], bins=40, density=True, alpha=0.55, color=fail, label="failure"
        )
        ax.set_title(col, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(frameon=False)
    for ax in list(axes.flat)[len(numeric) :]:
        ax.axis("off")
    fig.suptitle("Sensor distributions: normal operation vs failure (density)")
    fig.tight_layout()
    fig.savefig(out_dir / "distributions.png", dpi=130)
    plt.close(fig)

    # Correlation matrix
    corr = df[numeric + [C.TARGET]].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation.png", dpi=130)
    plt.close(fig)

    # Torque vs speed scatter coloured by failure
    fig, ax = plt.subplots(figsize=(6.5, 5))
    normal, failed = df[df[C.TARGET] == 0], df[df[C.TARGET] == 1]
    ax.scatter(normal[C.ROT_SPEED], normal[C.TORQUE], s=4, alpha=0.25, color=ok, label="no failure")
    ax.scatter(failed[C.ROT_SPEED], failed[C.TORQUE], s=12, alpha=0.8, color=fail, label="failure")
    ax.set(
        xlabel="Rotational speed [rpm]",
        ylabel="Torque [Nm]",
        title="Failures cluster at the edges of the operating window",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "torque_vs_speed.png", dpi=130)
    plt.close(fig)

    print(f"[eda] summary and figures written to {out_dir}")
    print(pd.read_csv(data_path).head().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory data analysis")
    parser.add_argument("--data", type=Path, default=C.DATA_PATH)
    parser.add_argument("--out", type=Path, default=C.REPORTS_DIR / "eda")
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
