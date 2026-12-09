import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
RESULT_DIR = SCRIPT_DIR / "results"
DEFAULT_GLOB = "*_current_dataset_lagrangian_metrics.csv"


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def find_default_csv_files():
    if not RESULT_DIR.exists():
        return []
    return sorted(RESULT_DIR.glob(DEFAULT_GLOB))


def load_lambda_history(csv_path):
    csv_path = resolve_path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Lambda metrics file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "global_train_idx" not in df.columns:
        raise ValueError(f"Missing global_train_idx column in: {csv_path}")

    lambda_columns = [
        column
        for column in df.columns
        if column.startswith("user_") and column.endswith("_lambda")
    ]
    summary_columns = [
        column
        for column in ("lambda_mean", "lambda_max")
        if column in df.columns
    ]
    if not lambda_columns and not summary_columns:
        raise ValueError(f"No lambda columns found in: {csv_path}")

    keep_columns = ["global_train_idx"] + summary_columns + lambda_columns
    grouped = (
        df[keep_columns]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["global_train_idx"])
        .groupby("global_train_idx", as_index=False)
        .mean(numeric_only=True)
        .sort_values("global_train_idx")
    )
    if grouped.empty:
        raise ValueError(f"No valid lambda rows found in: {csv_path}")

    if "lambda_mean" not in grouped.columns and lambda_columns:
        grouped["lambda_mean"] = grouped[lambda_columns].mean(axis=1)
    if "lambda_max" not in grouped.columns and lambda_columns:
        grouped["lambda_max"] = grouped[lambda_columns].max(axis=1)

    return csv_path, grouped, lambda_columns


def label_from_path(csv_path):
    name = csv_path.stem
    return name.replace("_current_dataset_lagrangian_metrics", "").upper()


def plot_lambda_curves(csv_files=None, output_path="results/lambda_curves.png", plot_users=True):
    if csv_files is None or len(csv_files) == 0:
        csv_files = find_default_csv_files()
    csv_files = [resolve_path(path) for path in csv_files]
    if not csv_files:
        raise FileNotFoundError(
            f"No lambda metrics files found. Expected files like: {RESULT_DIR / DEFAULT_GLOB}"
        )

    output_path = resolve_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2 if plot_users else 1,
        1,
        figsize=(8.0, 6.0 if plot_users else 4.6),
        sharex=True,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    summary_ax = axes[0]
    user_ax = axes[1] if plot_users else None

    plotted_count = 0
    for csv_file in csv_files:
        try:
            csv_path, grouped, lambda_columns = load_lambda_history(csv_file)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[Skip] {exc}")
            continue

        label = label_from_path(csv_path)
        x = grouped["global_train_idx"].to_numpy(dtype=float)
        summary_ax.plot(x, grouped["lambda_mean"], label=f"{label} mean", linewidth=2.0)
        summary_ax.plot(x, grouped["lambda_max"], label=f"{label} max", linestyle="--", linewidth=1.8)

        if plot_users and lambda_columns:
            for column in lambda_columns:
                user_label = column.replace("_lambda", "").replace("_", " ")
                user_ax.plot(
                    x,
                    grouped[column],
                    linewidth=1.0,
                    alpha=0.75,
                    label=f"{label} {user_label}",
                )

        plotted_count += 1
        print(
            f"[Load] {label}: {csv_path}, "
            f"points={len(grouped)}, "
            f"last_lambda_mean={grouped['lambda_mean'].iloc[-1]:.4f}, "
            f"last_lambda_max={grouped['lambda_max'].iloc[-1]:.4f}"
        )

    if plotted_count == 0:
        raise ValueError("No lambda curves were plotted.")

    summary_ax.set_ylabel("Lambda")
    summary_ax.grid(True, linestyle="--", alpha=0.45)
    summary_ax.legend()

    if plot_users:
        user_ax.set_xlabel("Trained Dataset Count")
        user_ax.set_ylabel("User Lambda")
        user_ax.grid(True, linestyle="--", alpha=0.45)
        user_ax.legend(ncol=2, fontsize=8)
    else:
        summary_ax.set_xlabel("Trained Dataset Count")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    print(f"Saved lambda figure to: {output_path}")
    print(f"Saved lambda figure to: {pdf_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Lagrangian lambda curves from metrics CSV files.")
    parser.add_argument(
        "--csv",
        nargs="*",
        default=None,
        help="One or more lagrangian metrics CSV files. Defaults to results/*_current_dataset_lagrangian_metrics.csv.",
    )
    parser.add_argument(
        "--output",
        default="results/lambda_curves.png",
        help="Output image path. A PDF with the same stem is also saved.",
    )
    parser.add_argument(
        "--no-users",
        action="store_true",
        help="Only plot lambda_mean and lambda_max, without per-user lambda curves.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_lambda_curves(
        csv_files=args.csv,
        output_path=args.output,
        plot_users=not args.no_users,
    )
