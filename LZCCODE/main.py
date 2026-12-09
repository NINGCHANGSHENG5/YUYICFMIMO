import inspect
import csv
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import tensorflow as tf

from environment import Environment
from buffer import Replay_Buffer
import ddpg as agent_ddpg
import sac as agent_sac
import td3 as agent_td3
import ppo as agent_ppo


def save_agent_weights(agent, weights_dir):
    weights_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(agent, "actor") and hasattr(agent.actor, "model"):
        agent.actor.model.save_weights(str(weights_dir / "actor_dataset.h5"))

    if not hasattr(agent, "critic"):
        return

    if hasattr(agent.critic, "model"):
        agent.critic.model.save_weights(str(weights_dir / "critic_dataset.h5"))
        if hasattr(agent, "cost_critic") and agent.cost_critic is not None:
            agent.cost_critic.model.save_weights(str(weights_dir / "cost_critic_dataset.h5"))
        if hasattr(agent, "critic_2") and hasattr(agent.critic_2, "model"):
            agent.critic_2.model.save_weights(str(weights_dir / "critic_2_dataset.h5"))
    elif hasattr(agent.critic, "q1_model") and hasattr(agent.critic, "q2_model"):
        agent.critic.q1_model.save_weights(str(weights_dir / "critic_q1_dataset.h5"))
        agent.critic.q2_model.save_weights(str(weights_dir / "critic_q2_dataset.h5"))
        if hasattr(agent, "cost_critic") and agent.cost_critic is not None:
            agent.cost_critic.q1_model.save_weights(str(weights_dir / "cost_critic_q1_dataset.h5"))
            agent.cost_critic.q2_model.save_weights(str(weights_dir / "cost_critic_q2_dataset.h5"))

    normalizer = getattr(getattr(agent, "env", None), "state_normalizer", None)
    if normalizer is not None:
        np.savez(
            weights_dir / "state_normalizer.npz",
            mean=normalizer.mean,
            var=normalizer.var,
            count=np.asarray(normalizer.count),
        )


def validation_score(summary):
    return (
        float(summary["test_satisfied_users"]),
        -float(summary["mean_violation"]),
        float(summary["min_rate_mean"]),
        float(summary["min_rate_5pct"]),
        float(summary["ep_lagrangian_ret"]),
        float(summary["mean_rate"]),
    )


def save_best_validation_metadata(best_dir, summary, completed_episodes, trained_steps):
    best_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "completed_episodes": int(completed_episodes),
        "trained_steps": int(trained_steps),
        "validation_score": list(validation_score(summary)),
        "summary": {key: float(value) for key, value in summary.items()},
    }
    with (best_dir / "best_validation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

def make_env_and_buffer(
    dataset_id,
    reset_replay_buffer=True,
    state_normalizer=None,
    update_state_normalizer=True,
    normalize_state=True,
    reward_mode="min",
    sort_users_by_admission_rate=False,
    handle_infeasible_users=True,
    log_feasibility=True,
):
    data = sio.loadmat(f"dataset/data{dataset_id}.mat")
    nb_ap = int(data["M"])
    nb_users = int(data["K"])
    pd = np.array(data["Pd"])
    env = Environment(
        data=data,
        nb_AP=nb_ap,
        nb_Users=nb_users,
        transmission_power=pd,
        seed=0,
        sort_users_by_admission_rate=sort_users_by_admission_rate,
        state_normalizer=state_normalizer,
        update_state_normalizer=update_state_normalizer,
        normalize_state=normalize_state,
        reward_mode=reward_mode,
        dataset_id=dataset_id,
        handle_infeasible_users=handle_infeasible_users,
        log_feasibility=log_feasibility,
    )
    replay_buffer = None
    if reset_replay_buffer:
        replay_buffer = Replay_Buffer(
            max_buffer_size=1000000,
            batch_size=256,
            state_dim=env.state_dim,
            action_dim=env.action_dim,
            dflt_dtype="float32",
            store_violations=True,
            nb_users=nb_users,
        )
    return data, nb_ap, nb_users, pd, env, replay_buffer


class MultiDatasetEnvironment:
    def __init__(
        self,
        dataset_ids,
        dataset_dir="dataset",
        seed=0,
        sort_users_by_admission_rate=False,
        state_normalizer=None,
        update_state_normalizer=True,
        normalize_state=True,
        reward_mode="min",
        episodes_per_dataset=1,
        max_episode_steps=None,
        schedule_mode="block",
        num_cycles=1,
        handle_infeasible_users=True,
        log_feasibility=True,
    ):
        self.dataset_ids = list(dataset_ids)
        if len(self.dataset_ids) == 0:
            raise ValueError("dataset_ids must not be empty.")
        self.dataset_dir = Path(dataset_dir)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.sort_users_by_admission_rate = sort_users_by_admission_rate
        self.state_normalizer = state_normalizer
        self.update_state_normalizer = update_state_normalizer
        self.normalize_state = normalize_state
        self.reward_mode = reward_mode
        self.handle_infeasible_users = handle_infeasible_users
        self.log_feasibility = log_feasibility
        self.episodes_per_dataset = episodes_per_dataset
        self.max_episode_steps = max_episode_steps
        self.current_episode_step = 0
        self.schedule_mode = schedule_mode
        self.num_cycles = num_cycles
        self.episode_schedule = self._build_episode_schedule()
        self.episode_schedule_idx = 0
        self.current_dataset_id = None
        self.current_env = None

        data = self._load_dataset(self.dataset_ids[0])
        self.M = int(data["M"])
        self.K = int(data["K"])
        self.Pd = np.array(data["Pd"])
        self.state_dim = self.M * self.K + self.K
        self.action_dim = self.M * self.K
        self.observation_shape = (self.state_dim,)
        self.action_space = (self.action_dim,)

        bootstrap_env = self._make_env(self.dataset_ids[0], update_state_normalizer=False)
        self.state_normalizer = bootstrap_env.state_normalizer
        self.min_rate = bootstrap_env.min_rate

    def _build_episode_schedule(self):
        schedule = []
        for _ in range(self.num_cycles):
            for dataset_id in self.dataset_ids:
                schedule.extend([int(dataset_id)] * self.episodes_per_dataset)
        if self.schedule_mode == "balanced_shuffle":
            self.rng.shuffle(schedule)
        elif self.schedule_mode != "block":
            raise ValueError(
                f"Unsupported schedule_mode={self.schedule_mode!r}. "
                "Use 'balanced_shuffle' or 'block'."
            )
        return schedule

    def _next_dataset_id(self):
        if self.episode_schedule_idx >= len(self.episode_schedule):
            self.episode_schedule = self._build_episode_schedule()
            self.episode_schedule_idx = 0
        dataset_id = int(self.episode_schedule[self.episode_schedule_idx])
        self.episode_schedule_idx += 1
        return dataset_id

    def _load_dataset(self, dataset_id):
        return sio.loadmat(str(self.dataset_dir / f"data{dataset_id}.mat"))

    def _make_env(self, dataset_id, update_state_normalizer):
        data = self._load_dataset(dataset_id)
        nb_ap = int(data["M"])
        nb_users = int(data["K"])
        if nb_ap != self.M or nb_users != self.K:
            raise ValueError(
                f"Dataset {dataset_id} has M={nb_ap}, K={nb_users}, "
                f"but MultiDatasetEnvironment expects M={self.M}, K={self.K}."
            )
        return Environment(
            data=data,
            nb_AP=nb_ap,
            nb_Users=nb_users,
            transmission_power=np.array(data["Pd"]),
            seed=int(self.rng.integers(0, 2**31 - 1)),
            sort_users_by_admission_rate=self.sort_users_by_admission_rate,
            state_normalizer=self.state_normalizer,
            update_state_normalizer=update_state_normalizer,
            normalize_state=self.normalize_state,
            reward_mode=self.reward_mode,
            dataset_id=dataset_id,
            handle_infeasible_users=self.handle_infeasible_users,
            log_feasibility=self.log_feasibility,
        )

    def reset(self, deterministic=False):
        if deterministic:
            dataset_id = self.dataset_ids[0]
        else:
            dataset_id = self._next_dataset_id()
        self.current_dataset_id = dataset_id
        self.current_env = self._make_env(
            dataset_id,
            update_state_normalizer=self.update_state_normalizer,
        )
        self.current_episode_step = 0
        return self.current_env.reset(deterministic=deterministic)

    def step(self, action_t, lambdas=None):
        if self.current_env is None:
            self.reset()
        next_state, reward, done, info = self.current_env.step(action_t, lambdas=lambdas)
        self.current_episode_step += 1
        reached_time_limit = (
            self.max_episode_steps is not None
            and self.current_episode_step >= self.max_episode_steps
        )
        done = bool(done) or reached_time_limit
        if isinstance(info, dict):
            info["dataset_id"] = self.current_dataset_id
            info["episode_step"] = self.current_episode_step
            info["time_limit_reached"] = reached_time_limit
            info["dataset_switch_terminal"] = reached_time_limit
        return next_state, reward, np.float32(done), info

    def get_betaa_only_state(self):
        if self.current_env is None:
            self.reset(deterministic=True)
        return self.current_env.get_betaa_only_state()


def write_rates_header(rates_history_path, nb_users):
    with rates_history_path.open("w", newline="") as rates_file:
        rates_writer = csv.writer(rates_file)
        rates_writer.writerow(
            ["cycle", "global_train_idx", "dataset_id", "test_step"]
            + [f"user_{user_idx + 1}_rate" for user_idx in range(nb_users)]
        )


def write_lagrangian_metrics_header(lagrangian_metrics_path, nb_users):
    with lagrangian_metrics_path.open("w", newline="") as metrics_file:
        metrics_writer = csv.writer(metrics_file)
        metrics_writer.writerow(
            [
                "cycle",
                "global_train_idx",
                "dataset_id",
                "test_return",
                "test_lagrangian_return",
                "test_cost",
                "test_lambda_weighted_cost",
                "test_satisfied_users",
                "mean_test_rate",
                "min_test_rate",
                "mean_test_violation",
                "test_jc",
                "test_penalized_objective",
                "lambda_mean",
                "lambda_max",
            ]
            + [f"user_{user_idx + 1}_mean_violation" for user_idx in range(nb_users)]
            + [f"user_{user_idx + 1}_lambda" for user_idx in range(nb_users)]
        )


def write_test_headers(rates_history_path, lagrangian_metrics_path, nb_users):
    write_rates_header(rates_history_path, nb_users)
    write_lagrangian_metrics_header(lagrangian_metrics_path, nb_users)


def assert_env_matches_agent(agent, env, dataset_label):
    expected = {
        "M": getattr(agent, "nb_AP", getattr(agent.env, "M", None)),
        "K": getattr(agent, "nb_Users", getattr(agent.env, "K", None)),
        "state_dim": getattr(agent, "state_dim", None),
        "action_dim": getattr(agent, "action_dim", None),
    }
    current = {
        "M": getattr(env, "M", None),
        "K": getattr(env, "K", None),
        "state_dim": getattr(env, "state_dim", None),
        "action_dim": getattr(env, "action_dim", None),
    }
    for key, expected_value in expected.items():
        if expected_value is not None and current[key] != expected_value:
            raise ValueError(
                f"{dataset_label} has {key}={current[key]}, "
                f"but the continuous model was initialized with {key}={expected_value}."
            )


def run_fixed_dataset_tests(
    agent,
    test_dataset_ids,
    cycle_idx,
    global_train_idx,
    test_steps,
    rates_history_path,
    lagrangian_metrics_path,
    normalize_state=True,
    reward_mode="min",
    handle_infeasible_users=True,
    log_feasibility=True,
):
    test_dataset_ids = list(test_dataset_ids)
    if len(test_dataset_ids) == 0:
        raise ValueError("test_dataset_ids must not be empty.")
    state_normalizer = getattr(agent.env, "state_normalizer", None)

    _, _, test_nb_users, _, _, _ = make_env_and_buffer(
        test_dataset_ids[0],
        reset_replay_buffer=False,
        state_normalizer=state_normalizer,
        update_state_normalizer=False,
        normalize_state=normalize_state,
        reward_mode=reward_mode,
        handle_infeasible_users=handle_infeasible_users,
        log_feasibility=log_feasibility,
    )

    returns = []
    lagrangian_returns = []
    costs = []
    weighted_costs = []
    lengths = []
    satisfied_users = []
    last_step_rates_list = []
    last_step_violations_list = []
    lambdas = np.zeros(test_nb_users, dtype=np.float32)

    write_rates_header(rates_history_path, test_nb_users)
    with rates_history_path.open("a", newline="") as rates_file:
        with lagrangian_metrics_path.open("a", newline="") as metrics_file:
            rates_writer = csv.writer(rates_file)
            metrics_writer = csv.writer(metrics_file)

            for test_dataset_id in test_dataset_ids:
                test_data, test_nb_ap, test_nb_users, test_pd, _, _ = make_env_and_buffer(
                    test_dataset_id,
                    reset_replay_buffer=False,
                    state_normalizer=state_normalizer,
                    update_state_normalizer=False,
                    normalize_state=normalize_state,
                    reward_mode=reward_mode,
                    handle_infeasible_users=handle_infeasible_users,
                    log_feasibility=log_feasibility,
                )
                eval_env = Environment(
                    data=test_data,
                    nb_AP=test_nb_ap,
                    nb_Users=test_nb_users,
                    transmission_power=test_pd,
                    sort_users_by_admission_rate=False,
                    state_normalizer=state_normalizer,
                    update_state_normalizer=False,
                    normalize_state=normalize_state,
                    reward_mode=reward_mode,
                    dataset_id=test_dataset_id,
                    handle_infeasible_users=handle_infeasible_users,
                    log_feasibility=log_feasibility,
                    seed=0,
                )
                assert_env_matches_agent(agent, eval_env, f"Test dataset {test_dataset_id}")

                test_result = agent.test(eval_env=eval_env, test_steps=test_steps)
                test_rates = np.array(test_result["rates"], dtype=np.float32)
                if test_rates.ndim == 1:
                    test_rates = np.expand_dims(test_rates, axis=0)
                if test_rates.shape[0] == 0:
                    raise ValueError(f"No test rates returned for dataset {test_dataset_id}.")

                last_step_rates = test_rates[-1].astype(np.float32)
                last_test_step = test_rates.shape[0]
                test_min_rate = float(eval_env.min_rate)
                test_violations = np.maximum(0.0, test_min_rate - last_step_rates).astype(np.float32)
                test_satisfied_users = float(np.sum(last_step_rates >= test_min_rate))
                lambdas = np.array(
                    agent.lambdas if getattr(agent, "lambdas", None) is not None else np.zeros(test_nb_users),
                    dtype=np.float32,
                )
                test_jc = float(np.mean(test_violations))
                test_step_reward = float(test_result["ep_ret"]) / max(float(test_result["ep_len"]), 1.0)
                test_penalized_objective = float(test_step_reward - np.dot(lambdas, test_violations))

                rates_writer.writerow(
                    [cycle_idx + 1, global_train_idx, test_dataset_id, last_test_step]
                    + last_step_rates.astype(float).tolist()
                )
                metrics_writer.writerow(
                    [
                        cycle_idx + 1,
                        global_train_idx,
                        test_dataset_id,
                        float(test_result["ep_ret"]),
                        float(test_result.get("ep_lagrangian_ret", test_result["ep_ret"])),
                        float(test_result["ep_cost"]),
                        float(test_result.get("ep_weighted_cost", 0.0)),
                        test_satisfied_users,
                        float(np.mean(last_step_rates)),
                        float(np.min(last_step_rates)),
                        float(np.mean(test_violations)),
                        test_jc,
                        test_penalized_objective,
                        float(np.mean(lambdas)),
                        float(np.max(lambdas)),
                    ]
                    + test_violations.astype(float).tolist()
                    + lambdas.astype(float).tolist()
                )

                returns.append(float(test_result["ep_ret"]))
                lagrangian_returns.append(float(test_result.get("ep_lagrangian_ret", test_result["ep_ret"])))
                costs.append(float(test_result["ep_cost"]))
                weighted_costs.append(float(test_result.get("ep_weighted_cost", 0.0)))
                lengths.append(float(test_result["ep_len"]))
                satisfied_users.append(test_satisfied_users)
                last_step_rates_list.append(last_step_rates)
                last_step_violations_list.append(test_violations)

                print(
                    f"[Test] data{test_dataset_id}.mat: "
                    f"LastStep = {last_test_step}, "
                    f"TestEpRet = {test_result['ep_ret']:.4f}, "
                    f"TestLagRet = {test_result.get('ep_lagrangian_ret', test_result['ep_ret']):.4f}, "
                    f"LastMeanRate = {np.mean(last_step_rates):.4f}, "
                    f"LastMeanViolation = {np.mean(test_violations):.6f}"
                )

    last_step_rates_array = np.vstack(last_step_rates_list)
    last_step_violations_array = np.vstack(last_step_violations_list)
    min_rate_mean = float(np.mean(np.min(last_step_rates_array, axis=1)))
    min_rate_5pct = float(np.percentile(np.min(last_step_rates_array, axis=1), 5))
    mean_user_violations = np.mean(last_step_violations_array, axis=0)
    mean_ep_reward = float(np.mean(returns) / max(np.mean(lengths), 1.0))
    test_jc = float(np.mean(mean_user_violations))
    test_penalized_objective = float(mean_ep_reward - np.dot(lambdas, mean_user_violations))
    summary = {
        "ep_ret": float(np.mean(returns)),
        "ep_lagrangian_ret": float(np.mean(lagrangian_returns)),
        "ep_cost": float(np.mean(costs)),
        "ep_weighted_cost": float(np.mean(weighted_costs)),
        "ep_len": float(np.mean(lengths)),
        "test_satisfied_users": float(np.mean(satisfied_users)),
        "mean_rate": float(np.mean(last_step_rates_array)),
        "mean_violation": float(np.mean(last_step_violations_array)),
        "min_rate_mean": min_rate_mean,
        "min_rate_5pct": min_rate_5pct,
        "Jc": test_jc,
        "penalized_objective": test_penalized_objective,
    }
    return summary, last_step_rates_array, last_step_violations_array, lambdas


if __name__ == "__main__":
    # Available: "DDPG", "TD3", "SAC", "PPO"
    agent_name = "DDPG"
    agent_name_upper = agent_name.upper()
    if agent_name_upper == "SAC":
        AgentClass = getattr(agent_sac, "SAC")
    elif agent_name_upper == "PPO":
        AgentClass = getattr(agent_ppo, "PPO")
    elif agent_name_upper == "TD3":
        AgentClass = getattr(agent_td3, "TD3")
    elif agent_name_upper == "DDPG":
        AgentClass = getattr(agent_ddpg, "DDPG")
    else:
        raise ValueError(f"Unsupported agent_name: {agent_name}")

    normalize_state = True
    reward_mode = "sum_rate"
    actor_arch = "gnn"
    handle_infeasible_users = True
    log_feasibility = True
    use_multi_dataset_env = True
    dataset_tests = True
    test_steps = 10
    test_every_n_episodes = 1000
    test_dataset_start_id = 2001
    test_dataset_end_id = 2200
    steps_per_episode = 10
    episodes_per_dataset = 1
    dataset_schedule_mode = "block"
    restore_best_at_end = False

    # One cycle means training on data1..data{datasets_per_cycle} once.
    datasets_per_cycle = 2000
    num_cycles = 1
    total_dataset_trains = datasets_per_cycle * num_cycles

    _, _, _, _, train_env0, _ = make_env_and_buffer(
        1,
        reset_replay_buffer=False,
        normalize_state=normalize_state,
        reward_mode=reward_mode,
        handle_infeasible_users=handle_infeasible_users,
        log_feasibility=log_feasibility,
    )
    state_normalizer = train_env0.state_normalizer
    test_dataset_ids = list(range(test_dataset_start_id, test_dataset_end_id + 1))
    _, _, test_nb_users, _, test_env0, _ = make_env_and_buffer(
        test_dataset_ids[0],
        reset_replay_buffer=False,
        state_normalizer=state_normalizer,
        update_state_normalizer=False,
        normalize_state=normalize_state,
        reward_mode=reward_mode,
        handle_infeasible_users=handle_infeasible_users,
        log_feasibility=log_feasibility,
    )
    if test_every_n_episodes <= 0:
        raise ValueError("test_every_n_episodes must be greater than 0.")
    for key, train_value, test_value in (
        ("M", train_env0.M, test_env0.M),
        ("K", train_env0.K, test_env0.K),
        ("state_dim", train_env0.state_dim, test_env0.state_dim),
        ("action_dim", train_env0.action_dim, test_env0.action_dim),
    ):
        if train_value != test_value:
            raise ValueError(
                f"Test dataset {test_dataset_ids[0]} has {key}={test_value}, "
                f"but training dataset 1 has {key}={train_value}."
            )

    print(f"Current training model: {AgentClass.__name__}")
    result_dir = Path("results")
    result_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path("weights")
    best_validation_dir = weights_dir / "best_validation"
    supported_params = inspect.signature(AgentClass.__init__).parameters
    total_training_steps_per_dataset = steps_per_episode * episodes_per_dataset
    total_training_steps = total_dataset_trains * total_training_steps_per_dataset
    replay_buffer_size = min(total_training_steps, 100000)
    warmup_steps = min(total_training_steps, 5 * 256)

    print(
        f"Start single multi-dataset-env train-and-test loop: {num_cycles} cycles, "
        f"{datasets_per_cycle} datasets/cycle, "
            f"{episodes_per_dataset} episodes/dataset, "
            f"{steps_per_episode} steps/episode, "
            f"reward_mode={reward_mode}, "
            f"actor_arch={actor_arch}, "
            f"handle_infeasible_users={handle_infeasible_users}, "
            f"fixed validation "
        f"{'enabled' if dataset_tests else 'disabled'}."
    )

    test_returns = []
    best_validation_score = None
    best_validation_summary = None
    rates_history_path = result_dir / f"{agent_name_upper.lower()}_current_dataset_test_rates.csv"
    lagrangian_metrics_path = result_dir / f"{agent_name_upper.lower()}_current_dataset_lagrangian_metrics.csv"
    if dataset_tests:
        write_test_headers(rates_history_path, lagrangian_metrics_path, test_nb_users)

    big_boss = None

    if use_multi_dataset_env:
        train_dataset_ids = list(range(1, datasets_per_cycle + 1))
        train_env = MultiDatasetEnvironment(
            dataset_ids=train_dataset_ids,
            seed=0,
            state_normalizer=state_normalizer,
            update_state_normalizer=True,
            normalize_state=normalize_state,
            reward_mode=reward_mode,
            episodes_per_dataset=episodes_per_dataset,
            max_episode_steps=steps_per_episode,
            schedule_mode=dataset_schedule_mode,
            num_cycles=num_cycles,
            handle_infeasible_users=handle_infeasible_users,
            log_feasibility=log_feasibility,
        )
        replay_buffer = Replay_Buffer(
            max_buffer_size=replay_buffer_size,
            batch_size=256,
            state_dim=train_env.state_dim,
            action_dim=train_env.action_dim,
            dflt_dtype="float32",
            store_violations=True,
            nb_users=train_env.K,
        )
        base_kwargs = dict(
            actor_weights=None,
            critic_weights=None,
            replay_buffer=replay_buffer,
            use_lagrangian=True,
            lambda_lr=0.01,
            cost_limit=0.0,
            lagrangian_cost_ema_beta=0.2,
            actor_arch=actor_arch,
            max_epsiode_steps=steps_per_episode,
            timestamp=total_dataset_trains * episodes_per_dataset + 1,
            lambda_init=2.0,
            lambda_max=10.0,
            sigma=0.15,
            sigma_final=0.05,
            sigma_decay=1e-4,
            n_warmup=warmup_steps,
            gradient_clip_norm=10.0,
            target_q_clip=300.0,
            auto_entropy_tuning=True,
            restore_best_at_end=restore_best_at_end,
        )
        agent_kwargs = {k: v for k, v in base_kwargs.items() if k in supported_params}
        big_boss = AgentClass(train_env, **agent_kwargs)
        print(
            f"Training one MultiDatasetEnvironment for {total_training_steps} total steps; "
            f"schedule_mode={dataset_schedule_mode}, "
            f"replay_buffer_size={replay_buffer_size}, warmup_steps={warmup_steps}."
        )
        eval_interval_steps = test_every_n_episodes * steps_per_episode
        trained_steps = 0
        while trained_steps < total_training_steps:
            chunk_steps = min(eval_interval_steps, total_training_steps - trained_steps)
            _, _, _ = big_boss.train(chunk_steps)
            trained_steps += chunk_steps
            completed_episodes = getattr(
                big_boss,
                "global_episode_count",
                trained_steps // steps_per_episode,
            )

            save_agent_weights(big_boss, weights_dir)
            print(
                f"Saved model weights after {completed_episodes} episodes "
                f"({trained_steps}/{total_training_steps} steps)."
            )

            if dataset_tests:
                test_summary, test_rates, test_violations, lambdas = run_fixed_dataset_tests(
                    agent=big_boss,
                    test_dataset_ids=test_dataset_ids,
                    cycle_idx=0,
                    global_train_idx=completed_episodes,
                    test_steps=test_steps,
                    rates_history_path=rates_history_path,
                    lagrangian_metrics_path=lagrangian_metrics_path,
                    normalize_state=normalize_state,
                    reward_mode=reward_mode,
                    handle_infeasible_users=handle_infeasible_users,
                    log_feasibility=log_feasibility,
                )
                test_returns.append(test_summary["ep_lagrangian_ret"])
                current_validation_score = validation_score(test_summary)
                if best_validation_score is None or current_validation_score > best_validation_score:
                    best_validation_score = current_validation_score
                    best_validation_summary = test_summary.copy()
                    save_agent_weights(big_boss, best_validation_dir)
                    save_best_validation_metadata(
                        best_validation_dir,
                        test_summary,
                        completed_episodes,
                        trained_steps,
                    )
                    print(
                        f"[BestValidation] Updated at {completed_episodes} episodes: "
                        f"SatisfiedUsers = {test_summary['test_satisfied_users']:.2f}, "
                        f"MeanViolation = {test_summary['mean_violation']:.6f}, "
                        f"MinRateMean = {test_summary['min_rate_mean']:.4f}, "
                        f"MeanRate = {test_summary['mean_rate']:.4f}. "
                        f"Saved to {best_validation_dir}"
                    )

                if big_boss.use_tensorboard and big_boss.writer:
                    with big_boss.writer.as_default():
                        tf.summary.scalar("Metrics/TestEpRet", test_summary["ep_ret"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestLagrangianEpRet", test_summary["ep_lagrangian_ret"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestEpCost", test_summary["ep_cost"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestWeightedEpCost", test_summary["ep_weighted_cost"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestEpLen", test_summary["ep_len"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestSatisfiedUsers", test_summary["test_satisfied_users"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestMeanRate", test_summary["mean_rate"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestMeanViolation", test_summary["mean_violation"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestMinRateMean", test_summary["min_rate_mean"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestMinRate5Pct", test_summary["min_rate_5pct"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestJc", test_summary["Jc"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestPenalizedObjective", test_summary["penalized_objective"], step=completed_episodes)
                        tf.summary.scalar("Metrics/TestLambdaMean", np.mean(lambdas), step=completed_episodes)
                        tf.summary.scalar("Metrics/TestLambdaMax", np.max(lambdas), step=completed_episodes)

                print(
                    f"Fixed-dataset validation result: "
                    f"TrainEpisodes = {completed_episodes}, "
                    f"TrainSteps = {trained_steps}, "
                    f"TestDatasets = {test_dataset_start_id}-{test_dataset_end_id}, "
                    f"MeanTestEpRet = {test_summary['ep_ret']:.4f}, "
                    f"MeanTestLagEpRet = {test_summary['ep_lagrangian_ret']:.4f}, "
                    f"MeanTestEpCost = {test_summary['ep_cost']:.6f}, "
                    f"MeanTestWeightedCost = {test_summary['ep_weighted_cost']:.6f}, "
                    f"MeanTestEpLen = {test_summary['ep_len']:.1f}, "
                    f"MeanSatisfiedUsers = {test_summary['test_satisfied_users']:.2f}, "
                    f"LastStepMeanRate = {test_summary['mean_rate']:.4f}, "
                    f"MinRateMean = {test_summary['min_rate_mean']:.4f}, "
                    f"MinRate5Pct = {test_summary['min_rate_5pct']:.4f}, "
                    f"LastStepMeanViolation = {test_summary['mean_violation']:.6f}, "
                    f"Jc = {test_summary['Jc']:.6f}, "
                    f"PenalizedObjective = {test_summary['penalized_objective']:.4f}, "
                    f"LambdaMean = {np.mean(lambdas):.4f}, "
                    f"SavedRates = {rates_history_path}"
                )

        print(f"\n{'=' * 60}")
        print(f"Training finished. Total fixed-dataset tests: {len(test_returns)}")
        if len(test_returns) > 0:
            print(f"Mean test lagrangian reward: {np.mean(test_returns):.4f}, Std: {np.std(test_returns):.4f}")
            print(f"Latest test user rates saved to: {rates_history_path}")
            print(f"Latest lagrangian metrics saved to: {lagrangian_metrics_path}")
        if best_validation_summary is not None:
            print(
                f"Best validation saved to {best_validation_dir}: "
                f"SatisfiedUsers = {best_validation_summary['test_satisfied_users']:.2f}, "
                f"MeanViolation = {best_validation_summary['mean_violation']:.6f}, "
                f"MinRateMean = {best_validation_summary['min_rate_mean']:.4f}, "
                f"MeanRate = {best_validation_summary['mean_rate']:.4f}"
            )
        print(f"{'=' * 60}")
