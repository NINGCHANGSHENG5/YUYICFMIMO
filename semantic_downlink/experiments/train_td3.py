import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from LZCCODE.generate_downlink_scenario import build_scenario
from semantic_downlink.algorithms.baselines import gain_proportional_power, uniform_power
from semantic_downlink.algorithms.semantic_greedy import semantic_greedy_power
from semantic_downlink.algorithms.td3 import ReplayBuffer, TD3
from semantic_downlink.experiments.run_baselines import INPUTS, PACKAGE, summarize, write_json
from semantic_downlink.simulation.downlink_model import assess_allocation, load_semantic_table, lookup_semantic
from semantic_downlink.simulation.td3_environment import ACTION_LIMIT, SemanticPowerEnvironment


SPLIT_STARTS = {"train": 10001, "validation": 20001, "test": 30001}


def scenario_split(split, count):
    start = SPLIT_STARTS[split]
    return [build_scenario(seed) for seed in range(start, start + count)]


def actor_power(agent, environment, scenario):
    state = environment.reset(scenario)
    for _ in range(environment.episode_steps):
        state, _, _ = environment.step(agent.act(state))
    return environment.power


def validate(agent, environment, scenarios):
    totals, passes, unknown = [], [], []
    for scenario in scenarios:
        actor_power(agent, environment, scenario)
        lookup = lookup_semantic(environment.sinr, environment.table, environment.min_similarity)
        totals.append(np.nansum(lookup.score))
        passes.append(lookup.selected_symbols > 0)
        unknown.append(np.isnan(lookup.score))
    return {
        "mean_total_s_se_lower_bound": float(np.mean(totals)),
        "user_pass_rate_lower_bound": float(np.mean(passes)),
        "unknown_user_fraction": float(np.mean(unknown)),
    }


def evaluate_test(agent, environment, scenarios, detail_path):
    table, threshold = environment.table, environment.min_similarity
    policies = {
        "uniform": uniform_power,
        "gain_proportional": gain_proportional_power,
        "semantic_greedy": lambda scenario: semantic_greedy_power(scenario, table, min_similarity=threshold),
        "semantic_td3": lambda scenario: actor_power(agent, environment, scenario),
    }
    timings = {name: [] for name in policies}
    evaluations = []
    with detail_path.open("w", encoding="utf-8") as details:
        for scenario in scenarios:
            methods = {}
            for name, policy in policies.items():
                start = perf_counter()
                power = policy(scenario)
                timings[name].append((perf_counter() - start) * 1000)
                methods[name] = assess_allocation(scenario, power, table, min_similarity=threshold)
            evaluations.append(methods)
            details.write(json.dumps({"scenario_seed": scenario["seed"], "methods": methods}, allow_nan=False) + "\n")
    summary = summarize(evaluations)
    for name, metrics in summary["methods"].items():
        metrics["mean_total_s_se_lower_bound_all_scenarios"] = float(np.mean([
            sum(row["semantic_normalized_se"] or 0.0 for row in evaluation[name]) for evaluation in evaluations
        ]))
        metrics["decision_time_median_ms"] = float(np.median(timings[name]))
        metrics["decision_time_p95_ms"] = float(np.percentile(timings[name], 95))
    return summary


def train(options, output_dir):
    torch.set_num_threads(options.threads)
    torch.manual_seed(options.seed)
    random = np.random.default_rng(options.seed)
    table = load_semantic_table(INPUTS / "sem_table.mat")
    train_scenarios = scenario_split("train", options.train_scenarios)
    validation_scenarios = scenario_split("validation", options.validation_scenarios)
    environment = SemanticPowerEnvironment(table, episode_steps=options.episode_steps)
    evaluation_environment = SemanticPowerEnvironment(table, episode_steps=options.episode_steps)

    state = environment.reset(train_scenarios[random.integers(len(train_scenarios))])
    action_size = int(np.prod(environment.power_shape))
    agent = TD3(state.size, action_size, ACTION_LIMIT, hidden_size=options.hidden_size)
    replay = ReplayBuffer(state.size, action_size, min(options.steps, 100_000))
    best_key = (-np.inf, -np.inf)
    best_step = None
    best_metrics = None
    checkpoint = output_dir / "best_actor.pt"
    losses = []
    start_time = perf_counter()
    with (output_dir / "training_log.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, options.steps + 1):
            if step <= options.warmup:
                action = random.uniform(-ACTION_LIMIT, ACTION_LIMIT, size=action_size).astype(np.float32)
            else:
                noise = random.normal(0, 0.1 * ACTION_LIMIT, size=action_size)
                action = np.clip(agent.act(state) + noise, -ACTION_LIMIT, ACTION_LIMIT).astype(np.float32)
            next_state, reward, terminal = environment.step(action)
            replay.add(state, action, reward, next_state, terminal)
            if step > options.warmup and replay.size >= options.batch_size:
                losses.append(agent.update(replay.sample(options.batch_size, random)))
                if not np.isfinite(losses[-1]):
                    raise RuntimeError(f"Non-finite critic loss at step {step}")
            state = next_state if not terminal else environment.reset(train_scenarios[random.integers(len(train_scenarios))])

            if step % options.eval_every == 0 or step == options.steps:
                metrics = validate(agent, evaluation_environment, validation_scenarios)
                key = (metrics["mean_total_s_se_lower_bound"], metrics["user_pass_rate_lower_bound"])
                if key > best_key and agent.update_count:
                    best_key, best_step, best_metrics = key, step, metrics
                    torch.save(agent.actor.state_dict(), checkpoint)
                record = {"step": step, "updates": agent.update_count, **metrics,
                          "critic_loss_mean": float(np.mean(losses)) if losses else None,
                          "elapsed_s": round(perf_counter() - start_time, 2)}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record, allow_nan=False), flush=True)
                losses.clear()

    training_seconds = perf_counter() - start_time
    agent.actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    test_scenarios = scenario_split("test", options.test_scenarios)
    result = {
        "configuration": {key: value for key, value in vars(options).items() if key != "output_dir"},
        "model": {"state_size": state.size, "action_size": action_size, "action_limit": ACTION_LIMIT},
        "split_seed_starts": SPLIT_STARTS,
        "min_similarity": environment.min_similarity,
        "ap_power_w": train_scenarios[0]["ap_power_w"],
        "training_seconds": training_seconds,
        "best_validation_step": best_step,
        "best_validation": best_metrics,
        "test": evaluate_test(agent, evaluation_environment, test_scenarios, output_dir / "test_scenarios.jsonl"),
    }
    write_json(output_dir / "train_summary.json", result)
    print(output_dir / "train_summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train a plain semantic TD3 power-allocation baseline on CPU.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=24_000)
    parser.add_argument("--warmup", type=int, default=1_500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--episode-steps", type=int, default=3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=4_000)
    parser.add_argument("--train-scenarios", type=int, default=2_000)
    parser.add_argument("--validation-scenarios", type=int, default=200)
    parser.add_argument("--test-scenarios", type=int, default=500)
    parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args()
    if not (options.seed >= 0 and 0 <= options.warmup < options.steps and 1 <= options.batch_size <= options.steps):
        parser.error("Check the random seed, warmup, batch size, and number of training steps")
    if min(options.episode_steps, options.hidden_size, options.threads, options.eval_every) < 1:
        parser.error("Episode length, hidden size, threads and evaluation interval must be positive")
    if any(not 1 <= count <= 10_000 for count in (
        options.train_scenarios, options.validation_scenarios, options.test_scenarios
    )):
        parser.error("Each scenario split must contain 1 to 10000 scenarios")
    output_dir = (options.output_dir or PACKAGE / "results" / "td3_baseline" / f"seed_{options.seed}").resolve()
    if INPUTS.parent.resolve() in (output_dir, *output_dir.parents):
        parser.error("Write results outside LZCCODE")
    output_dir.mkdir(parents=True, exist_ok=False)
    train(options, output_dir)


if __name__ == "__main__":
    main()
