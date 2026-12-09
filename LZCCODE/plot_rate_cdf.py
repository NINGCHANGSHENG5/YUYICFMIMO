from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat


SCRIPT_DIR = Path(__file__).resolve().parent
RESULT_DIR = SCRIPT_DIR / "results"
SEARCH_DIRS = [
    RESULT_DIR,
    SCRIPT_DIR,
    SCRIPT_DIR.parent / "larglang" / "results",
    SCRIPT_DIR.parent / "larglang",
    SCRIPT_DIR.parent / "compare",
    SCRIPT_DIR.parent / "single_data",
]

BASELINE_FILES = {
    "Uniform": [
        ("uniform_CDF.mat", "all_rates_uniform"),
        ("baseline_uniform_maxmin_rates.mat", "all_rates_uniform"),
    ],
    "Max-Min": [
        ("max_min_CDF_all_users.mat", "all_rates_maxmin"),
        ("baseline_uniform_maxmin_rates.mat", "all_rates_maxmin"),
    ],
    "Max-Sum": [
        ("WMMSE_CDF_data_M15_k5.mat", "all_rates_maxsum"),
        ("WMMSE_CDF_data_M15_K5.mat", "all_rates_maxsum"),
        ("WMMSE_CDF_data_M15_K5.mat", "all_rates_wmmse"),
    ],
}

BASELINE_STYLES = {
    "Uniform": {"color": "black", "linestyle": ":", "linewidth": 2.0},
    "Max-Min": {"color": "tab:purple", "linestyle": "--", "linewidth": 2.0},
    "Max-Sum": {"color": "tab:brown", "linestyle": "-.", "linewidth": 2.0},
}

CSV_CURVES = [
    {
        "label": "DDPG",
        "path": "results/ddpg_current_dataset_test_rates.csv",
        "style": {"color": "tab:blue", "linestyle": "-", "linewidth": 2.2},
    },
    {
        "label": "PPO",
        "path": "results/ppo_current_dataset_test_rates.csv",
        "style": {"color": "tab:orange", "linestyle": "-", "linewidth": 2.2},
    },
    {
        "label": "TD3",
        "path": "results/td3_current_dataset_test_rates.csv",
        "style": {"color": "tab:green", "linestyle": "-", "linewidth": 2.2},
    },
    {
        "label": "SAC",
        "path": "results/sac_current_dataset_test_rates.csv",
        "style": {"color": "tab:red", "linestyle": "-", "linewidth": 2.2},
    },
]


def compute_cdf(rates):
    sorted_rates = np.sort(rates)
    cdf = np.arange(1, sorted_rates.size + 1) / sorted_rates.size
    return sorted_rates, cdf


def load_baseline_rates(candidates):
    for directory in SEARCH_DIRS:
        for filename, variable_name in candidates:
            path = directory / filename
            if not path.exists():
                continue

            data = loadmat(path)
            if variable_name not in data:
                continue

            rates = np.asarray(data[variable_name], dtype=float).reshape(-1)
            rates = rates[np.isfinite(rates)]
            if rates.size == 0:
                continue

            return path, variable_name, rates

    return None, None, None


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path

    return SCRIPT_DIR / path


def load_csv_rates(csv_path):
    csv_path = resolve_path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Rate file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    rate_columns = [
        column
        for column in df.columns
        if column.startswith("user_") and column.endswith("_rate")
    ]
    if not rate_columns:
        raise ValueError(f"No user rate columns found in: {csv_path}")

    rates = df[rate_columns].to_numpy(dtype=float).reshape(-1)
    rates = rates[np.isfinite(rates)]
    if rates.size == 0:
        raise ValueError(f"No valid user rates found in: {csv_path}")

    return csv_path, rates


def normalize_csv_curves(csv_curves):
    if csv_curves is None:
        return CSV_CURVES

    if isinstance(csv_curves, (str, Path)):
        return [
            {
                "label": Path(csv_curves).stem,
                "path": csv_curves,
                "style": {"linewidth": 2.2},
            }
        ]

    return csv_curves


def plot_rate_cdf(
    csv_curves=None,
    output_path="results/rl_user_rate_cdf.png",
):
    csv_curves = normalize_csv_curves(csv_curves)
    output_path = resolve_path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.2, 5.0))
    plotted_csv_count = 0
    for curve in csv_curves:
        label = curve["label"]
        try:
            csv_path, rates = load_csv_rates(curve["path"])
        except FileNotFoundError as exc:
            print(f"[Skip] {label}: {exc}")
            continue

        sorted_rates, cdf = compute_cdf(rates)
        plt.plot(
            sorted_rates,
            cdf,
            label=f"{label} ({rates.size} users)",
            **curve.get("style", {}),
        )
        plotted_csv_count += 1
        print(
            f"[Load] {label}: {csv_path}, "
            f"count={rates.size}, mean={np.mean(rates):.4f}, "
            f"min={np.min(rates):.4f}, max={np.max(rates):.4f}"
        )

    if plotted_csv_count == 0:
        raise ValueError("No CSV curves were plotted.")

    for baseline_name, candidates in BASELINE_FILES.items():
        baseline_path, variable_name, baseline_rates = load_baseline_rates(candidates)
        if baseline_path is None:
            print(f"[Skip] Missing {baseline_name} baseline. Tried: {candidates}")
            continue

        baseline_x, baseline_cdf = compute_cdf(baseline_rates)
        plt.plot(
            baseline_x,
            baseline_cdf,
            label=f"{baseline_name} ({baseline_rates.size} users)",
            **BASELINE_STYLES[baseline_name],
        )
        print(
            f"[Load] {baseline_name}: {baseline_path}:{variable_name}, "
            f"count={baseline_rates.size}, mean={np.mean(baseline_rates):.4f}, "
            f"min={np.min(baseline_rates):.4f}, max={np.max(baseline_rates):.4f}"
        )

    plt.xlabel("User Rate (bit/s/Hz)")
    plt.ylabel("CDF")
    plt.xlim(left=0.0)
    plt.ylim(0.0, 1.0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    pdf_path = output_path.with_suffix(".pdf")
    plt.savefig(pdf_path)
    print(f"Saved CDF figure to: {output_path}")
    print(f"Saved CDF figure to: {pdf_path}")


if __name__ == "__main__":
    plot_rate_cdf()
