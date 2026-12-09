import argparse
import json
from pathlib import Path

import numpy as np

from LZCCODE.compare_downlink import SNR_GRID_DB
from semantic_downlink.experiments.run_baselines import PACKAGE, write_json


def load_run(path):
    report = json.loads((path / "train_summary.json").read_text(encoding="utf-8"))
    with (path / "test_scenarios.jsonl").open(encoding="utf-8") as details:
        cases = [json.loads(line) for line in details]
    if len(cases) != report["test"]["scenario_count"]:
        raise ValueError(f"Test details and summary disagree in {path}")
    return report, cases


def aggregate(paths):
    runs = [load_run(path) for path in paths]
    first_report, first_cases = runs[0]
    seeds = [report["configuration"]["seed"] for report, _ in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct")
    scenario_ids = [case["scenario_seed"] for case in first_cases]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Repeated test scenario IDs")
    for report, cases in runs[1:]:
        if [case["scenario_seed"] for case in cases] != scenario_ids:
            raise ValueError("Training runs must use the same ordered test scenarios")
        for field in ("min_similarity", "ap_power_w"):
            if report[field] != first_report[field]:
                raise ValueError(f"Different settings for {field}")

    methods = tuple(first_report["test"]["methods"])
    shared = [
        all(row["similarity_pass"] is not None for case in paired for users in case["methods"].values() for row in users)
        for paired in zip(*(cases for _, cases in runs))
    ]
    by_method = {}
    for name in methods:
        metrics = []
        for seed, (report, cases) in zip(seeds, runs):
            summary = report["test"]["methods"][name]
            users = [row for case in cases for row in case["methods"][name]]
            paired = [case["methods"][name] for case, keep in zip(cases, shared) if keep]
            metrics.append({
                "training_seed": seed,
                "mean_total_s_se_lower_bound": summary["mean_total_s_se_lower_bound_all_scenarios"],
                "pass_rate_lower_bound": summary["pass_rate_bounds_all_users"][0],
                "pass_rate_upper_bound": summary["pass_rate_bounds_all_users"][1],
                "below_table_fraction": sum(
                    row["sinr_db"] is not None and row["sinr_db"] < SNR_GRID_DB[0] for row in users
                ) / len(users),
                "above_table_fraction": sum(
                    row["sinr_db"] is not None and row["sinr_db"] > SNR_GRID_DB[-1] for row in users
                ) / len(users),
                "decision_time_median_ms": summary["decision_time_median_ms"],
                "mean_total_s_se_shared": float(np.mean([
                    sum(row["semantic_normalized_se"] for row in group) for group in paired
                ])) if paired else None,
                "user_pass_rate_shared": float(np.mean([
                    row["similarity_pass"] for group in paired for row in group
                ])) if paired else None,
            })
        fields = [field for field, value in metrics[0].items() if field != "training_seed" and value is not None]
        by_method[name] = {
            "mean_across_training_runs": {field: float(np.mean([run[field] for run in metrics])) for field in fields},
            "per_run": metrics,
        }
    return {
        "training_seeds": seeds,
        "scenario_count": len(scenario_ids),
        "common_fully_covered_scenarios": int(sum(shared)),
        "methods": by_method,
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize TD3 seeds on the same held-out scenarios.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    options = parser.parse_args()
    root = PACKAGE / "results" / "td3_baseline"
    summary = aggregate([root / f"seed_{seed}" for seed in options.seeds])
    write_json(root / "comparison_summary.json", summary)
    print(root / "comparison_summary.json")


if __name__ == "__main__":
    main()
