import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from LZCCODE.generate_downlink_scenario import build_scenario
from semantic_downlink.algorithms.baselines import gain_proportional_power, uniform_power
from semantic_downlink.algorithms.semantic_greedy import ROUNDS_PER_STEP, TRANSFER_STEPS, semantic_greedy_power
from semantic_downlink.simulation.downlink_model import assess_allocation, load_semantic_table


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parent
INPUTS = PROJECT / "LZCCODE" / "dataset"
METHODS = {"uniform": uniform_power, "gain_proportional": gain_proportional_power}


def evaluate_methods(scenario, table, min_similarity, rho=None, *, include_greedy=False):
    allocations = {name: allocate(scenario) for name, allocate in METHODS.items()}
    if include_greedy:
        allocations["semantic_greedy"] = semantic_greedy_power(
            scenario, table, min_similarity=min_similarity, normalized_ap_power=rho
        )
    return {
        name: assess_allocation(
            scenario, power, table, min_similarity=min_similarity, normalized_ap_power=rho
        )
        for name, power in allocations.items()
    }


def summarize(evaluations):
    paired = [
        result for result in evaluations
        if all(row["similarity_pass"] is not None for users in result.values() for row in users)
    ]
    methods = {}
    for name in evaluations[0]:
        all_users = [row for result in evaluations for row in result[name]]
        missing = sum(row["similarity_pass"] is None for row in all_users)
        passed = sum(row["similarity_pass"] is True for row in all_users)
        paired_users = [row for result in paired for row in result[name]]
        methods[name] = {
            "unknown_users": missing,
            "total_users": len(all_users),
            "pass_rate_bounds_all_users": [passed / len(all_users), (passed + missing) / len(all_users)],
            "mean_total_bit_se_all_scenarios": float(np.mean([
                sum(row["bit_se"] for row in result[name]) for result in evaluations
            ])),
            "mean_total_semantic_se_paired": float(np.mean([
                sum(row["semantic_normalized_se"] for row in result[name]) for result in paired
            ])) if paired else None,
            "pass_rate_paired": float(np.mean([row["similarity_pass"] for row in paired_users])) if paired else None,
            "all_users_pass_rate_paired": float(np.mean([
                all(row["similarity_pass"] for row in result[name]) for result in paired
            ])) if paired else None,
        }
    return {"scenario_count": len(evaluations), "fully_covered_paired_scenarios": len(paired), "methods": methods}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run paired pilot baselines for cell-free semantic downlink.")
    parser.add_argument("--scenario-count", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=3001)
    parser.add_argument("--ap-power-w", type=float, nargs="+", default=[0.05, 0.2, 0.8])
    parser.add_argument("--min-similarity", type=float, default=0.9)
    parser.add_argument("--include-greedy", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args()
    if options.scenario_count < 1 or options.seed_start < 0:
        parser.error("A positive scenario count and a nonnegative starting seed are required")
    if not np.all(np.isfinite(options.ap_power_w) & (np.asarray(options.ap_power_w) > 0)):
        parser.error("AP powers must be positive and finite")
    if not 0 <= options.min_similarity <= 1:
        parser.error("Similarity threshold must be in [0, 1]")

    preset = "pilot_semantic_greedy" if options.include_greedy else "pilot_baselines"
    output_dir = (options.output_dir or PACKAGE / "results" / preset).resolve()
    if INPUTS.parent.resolve() in (output_dir, *output_dir.parents):
        parser.error("Write results outside LZCCODE")
    table = load_semantic_table(INPUTS / "sem_table.mat")
    smoke = evaluate_methods(loadmat(INPUTS / "data1.mat"), table, options.min_similarity,
                             include_greedy=options.include_greedy)
    seeds = range(options.seed_start, options.seed_start + options.scenario_count)
    scenarios = [build_scenario(seed) for seed in seeds]
    sweep = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "pilot_scenarios.jsonl").open("w", encoding="utf-8") as details:
        for watts in options.ap_power_w:
            evaluations = [
                evaluate_methods(scenario, table, options.min_similarity, watts / scenario["noise_power_w"],
                                 include_greedy=options.include_greedy)
                for scenario in scenarios
            ]
            sweep.append({"ap_power_w": watts, **summarize(evaluations)})
            for seed, result in zip(seeds, evaluations):
                details.write(json.dumps({"seed": seed, "ap_power_w": watts, "methods": result}, allow_nan=False) + "\n")

    summary = {
        "scenario_seed_start": seeds.start,
        "scenario_seed_end": seeds.stop - 1,
        "min_similarity": options.min_similarity,
        "pilot_power_w": scenarios[0]["ap_power_w"],
        "pilot_and_duplex_overhead_included": False,
        "semantic_link_model": "AWGN lookup with statistical downlink SINR; no extrapolation",
        "data1_check": {name: sum(row["similarity_pass"] is True for row in users) for name, users in smoke.items()},
        "sweep": sweep,
    }
    if options.include_greedy:
        summary["semantic_greedy"] = {
            "initial_power": "gain_proportional",
            "transfer_steps": TRANSFER_STEPS,
            "max_rounds_per_step": ROUNDS_PER_STEP,
            "ranking": ["more passing users", "higher total S-SE", "smaller total similarity shortage"],
            "forbids_new_unknown_links": True,
        }
    write_json(output_dir / "data1_check.json", smoke)
    write_json(output_dir / "pilot_summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
