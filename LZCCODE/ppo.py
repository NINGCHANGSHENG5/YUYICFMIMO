import datetime
import random
import time

import numpy as np
import tensorflow as tf

from ppo_actor import Actor
from ppo_critic import Critic

try:
    import gym
except ImportError:
    gym = None


class PPO:
    def __init__(
        self,
        env,
        use_tensorboard=True,
        actor_weights=None,
        critic_weights=None,
        max_action=1,
        tow=0.001,
        discount_factor=0.99,
        actor_learning_rate=0.0005,
        critic_learning_rate=0.001,
        dtype='float32',
        timestamp=10000,
        max_epsiode_steps=200,
        n_warmup=200,
        sigma=0.1,
        sigma_final=0.0,
        sigma_decay=5e-4,
        replay_buffer=None,
        use_lagrangian=False,
        lambda_lr=0.0001,
        cost_limit=0.0,
        constraint_threshold=None,
        lagrangian_cost_ema_beta=0.9,
        lambda_init=0.1,
        lambda_max=10.0,
        restore_best_at_end=False,
    ):
        self.max_epsiode_steps = max_epsiode_steps
        self.timestamp = timestamp
        self.n_warmup = n_warmup
        self.dflt_dtype = dtype
        self.sigma = sigma
        self.sigma_final = sigma_final
        self.sigma_decay = sigma_decay
        self.gamma = discount_factor
        self.max_action = max_action
        self.min_action = 1e-6
        self.use_tensorboard = use_tensorboard
        self.device = '/GPU:0'
        self.restore_best_at_end = restore_best_at_end

        self.clip_ratio = 0.2
        self.gae_lambda = 0.95
        self.entropy_coeff = 0.001
        self.ppo_epochs = 10
        self.minibatch_size = 64

        np.random.seed(0)
        random.seed(0)
        tf.random.set_seed(0)

        self.env = env

        if gym is not None and isinstance(self.env, gym.Env):
            self.state_dim = env.observation_space.shape[0] if env.observation_space.shape != tuple() else 1
            self.action_dim = env.action_space.shape[0] if env.action_space.shape != tuple() else 1
            nb_AP = None
            nb_Users = None
        else:
            self.state_dim = env.state_dim
            self.action_dim = env.action_dim
            nb_AP = getattr(env, 'M', None)
            nb_Users = getattr(env, 'K', None)
        self.nb_AP = nb_AP
        self.nb_Users = nb_Users

        self.actor = Actor(self.state_dim, self.action_dim, actor_learning_rate, max_action, nb_AP=nb_AP, nb_Users=nb_Users)
        self.critic = Critic(self.state_dim, self.action_dim, critic_learning_rate)

        if actor_weights is not None:
            for variable, weight in zip(self.actor.model.weights, actor_weights):
                variable.assign(weight)
        if critic_weights is not None:
            for variable, weight in zip(self.critic.model.weights, critic_weights):
                variable.assign(weight)

        self.buffer = replay_buffer
        self.return1 = np.zeros(timestamp)

        self.use_lagrangian = use_lagrangian
        if constraint_threshold is not None:
            cost_limit = constraint_threshold
        self.cost_limit = cost_limit
        self.constraint_threshold = cost_limit
        self.lagrangian_cost_ema_beta = lagrangian_cost_ema_beta
        self.cost_ema = None
        if self.use_lagrangian:
            self.lambda_lr = lambda_lr
            self.lambda_max = lambda_max
            if self.lambda_max <= 0:
                raise ValueError("lambda_max must be greater than 0 when use_lagrangian=True.")
            self.lambdas = np.ones(self.env.K, dtype=np.float32) * lambda_init
            self.lambda_history = []
            self.constraint_violations_history = []

            print('[Lagrangian PPO] initialized')
            print(f'  - users: {self.env.K}')
            print(f'  - lambda_init: {lambda_init}')
            print(f'  - lambda_lr: {lambda_lr}')
            print(f'  - lambda_max: {lambda_max}')
            print(f'  - cost_limit: {self.cost_limit}')
        else:
            self.lambdas = None

        self.writer = None
        self.global_total_steps = 0
        self.global_episode_count = 0

    def _normalize_action_np(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.min_action, self.max_action)
        action = action.reshape(self.actor.num_rows, self.actor.num_cols)
        row_sums = np.sum(action, axis=1, keepdims=True)
        action = action / (row_sums + self.min_action)
        return action.astype(np.float32)

    def _cost_limit_array(self):
        if self.nb_Users is None:
            return np.asarray([self.cost_limit], dtype=np.float32)
        if np.isscalar(self.cost_limit):
            return np.ones(self.nb_Users, dtype=np.float32) * np.float32(self.cost_limit)
        cost_limit = np.asarray(self.cost_limit, dtype=np.float32).flatten()
        if cost_limit.shape[0] != self.nb_Users:
            raise ValueError(f"cost_limit must be scalar or have length {self.nb_Users}.")
        return cost_limit

    def update_lagrange_multipliers(self, episode_cost):
        cost_limit = self._cost_limit_array()
        if self.cost_ema is None:
            self.cost_ema = episode_cost.astype(np.float32)
        else:
            beta = float(self.lagrangian_cost_ema_beta)
            self.cost_ema = (
                beta * self.cost_ema
                + (1.0 - beta) * episode_cost
            ).astype(np.float32)
        cost_for_lambda_update = self.cost_ema
        self.lambdas = np.clip(
            self.lambdas + self.lambda_lr * (cost_for_lambda_update - cost_limit),
            0.0,
            self.lambda_max,
        ).astype(np.float32)
        self.lambda_history.append(self.lambdas.copy())
        self.constraint_violations_history.append(episode_cost.astype(np.float32).copy())
        return cost_for_lambda_update

    def _safe_env_step(self, action):
        try:
            if self.use_lagrangian:
                return self.env.step(action, lambdas=self.lambdas)
            return self.env.step(action)
        except TypeError:
            return self.env.step(action)

    def compute_gae(self, rewards, values):
        advantages = np.zeros_like(rewards, dtype=np.float32)
        returns = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        next_value = 0.0

        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * next_value - values[step]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[step] = gae
            returns[step] = advantages[step] + values[step]
            next_value = values[step]

        return advantages, returns

    def update_policy(self, states, actions, old_log_probs, advantages, returns):
        states = states.astype(np.float32)
        actions = actions.astype(np.float32)
        old_log_probs = old_log_probs.astype(np.float32)
        advantages = advantages.astype(np.float32)
        returns = returns.astype(np.float32)

        indices = np.arange(states.shape[0])
        actor_losses = []
        critic_losses = []
        entropy_values = []

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, states.shape[0], self.minibatch_size):
                end = start + self.minibatch_size
                batch_idx = indices[start:end]

                states_batch = tf.convert_to_tensor(states[batch_idx], dtype=tf.float32)
                actions_batch = tf.convert_to_tensor(actions[batch_idx], dtype=tf.float32)
                old_log_probs_batch = tf.convert_to_tensor(old_log_probs[batch_idx], dtype=tf.float32)
                advantages_batch = tf.convert_to_tensor(advantages[batch_idx], dtype=tf.float32)
                returns_batch = tf.convert_to_tensor(returns[batch_idx], dtype=tf.float32)

                with tf.GradientTape() as actor_tape, tf.GradientTape() as critic_tape:
                    means, log_stds = self.actor.model(states_batch)
                    values = tf.squeeze(self.critic.model(states_batch), axis=1)

                    raw_action_rows = tf.reshape(actions_batch, (-1, self.actor.num_rows, self.actor.num_cols))
                    new_log_probs = self.actor.normal_log_prob_tf(raw_action_rows, means, log_stds)

                    ratios = tf.exp(new_log_probs - old_log_probs_batch)
                    clipped_ratios = tf.clip_by_value(ratios, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                    surrogate_1 = ratios * advantages_batch
                    surrogate_2 = clipped_ratios * advantages_batch
                    policy_loss = -tf.reduce_mean(tf.minimum(surrogate_1, surrogate_2))

                    entropy = tf.reduce_mean(self.actor.normal_entropy_tf(log_stds))
                    actor_loss = policy_loss - self.entropy_coeff * entropy

                    critic_loss = tf.reduce_mean(tf.square(returns_batch - values))

                actor_grads = actor_tape.gradient(actor_loss, self.actor.model.trainable_variables)
                critic_grads = critic_tape.gradient(critic_loss, self.critic.model.trainable_variables)
                self.actor.adam_optimizer.apply_gradients(zip(actor_grads, self.actor.model.trainable_variables))
                self.critic.adam_optimizer.apply_gradients(zip(critic_grads, self.critic.model.trainable_variables))

                actor_losses.append(float(actor_loss.numpy()))
                critic_losses.append(float(critic_loss.numpy()))
                entropy_values.append(float(entropy.numpy()))

        if len(actor_losses) == 0:
            return None, None, None
        return np.mean(actor_losses), np.mean(critic_losses), np.mean(entropy_values)

    def train(self, num_steps=None):
        if num_steps is None:
            num_steps = self.timestamp

        total_steps = 0
        episode_steps = 0
        episode_return = 0
        episode_start_time = time.perf_counter()
        n_episode = 0
        result = []

        if self.use_tensorboard and self.writer is None:
            current_time = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            train_log_dir = 'logs/ppo/' + current_time
            self.writer = tf.summary.create_file_writer(train_log_dir)
            self.writer.set_as_default()
        elif not self.use_tensorboard:
            self.writer = None

        old_state = self.env.reset()
        max_reward_episode = -np.inf
        best_actor_weights = None
        best_critic_weights = None

        rollout_states = []
        rollout_actions = []
        rollout_rewards = []
        rollout_values = []
        rollout_log_probs = []
        rollout_violations = []
        last_info = None

        while total_steps < num_steps:
            action, raw_action, log_prob = self.actor.sample_action(old_state)
            value = self.critic.model(np.expand_dims(old_state, axis=0).astype(np.float32)).numpy()[0, 0]
            action = self._normalize_action_np(action)
            new_state, reward, done, info = self._safe_env_step(action)
            last_info = info
            constraint_violation = info.get('constraint_violations', np.zeros(self.env.K, dtype=np.float32)) if isinstance(info, dict) else np.zeros(self.env.K, dtype=np.float32)

            rollout_states.append(old_state.astype(np.float32))
            rollout_actions.append(raw_action.reshape(-1).astype(np.float32))
            rollout_rewards.append(np.float32(reward))
            rollout_values.append(np.float32(value))
            rollout_log_probs.append(np.float32(log_prob))
            rollout_violations.append(constraint_violation.astype(np.float32))

            episode_steps += 1
            episode_return += reward
            total_steps += 1
            self.global_total_steps += 1
            old_state = new_state
            terminal = bool(done) or episode_steps >= self.max_epsiode_steps or total_steps >= num_steps

            if terminal:
                rewards_array = np.array(rollout_rewards, dtype=np.float32)
                values_array = np.array(rollout_values, dtype=np.float32)
                violations_array = np.array(rollout_violations, dtype=np.float32)
                episode_cost_for_log = None
                episode_lagrangian_return = float(np.sum(rewards_array))
                episode_jc = 0.0
                episode_jc_for_lambda = 0.0
                episode_penalized_objective = episode_return / max(episode_steps, 1)

                if self.use_lagrangian:
                    episode_cost = np.sum(violations_array, axis=0).astype(np.float32)
                    episode_cost_for_lambda = episode_cost / max(len(violations_array), 1)
                    lambdas_for_penalty = self.lambdas.copy()
                    cost_for_lambda_update = self.update_lagrange_multipliers(episode_cost_for_lambda)
                    cost_limit = self._cost_limit_array()
                    episode_cost_for_log = episode_cost
                    penalties = np.sum(violations_array * lambdas_for_penalty.reshape(1, -1), axis=1).astype(np.float32)
                    adjusted_rewards = rewards_array - penalties
                    episode_lagrangian_return = float(np.sum(adjusted_rewards))
                    episode_jc = float(np.mean(episode_cost_for_lambda))
                    episode_jc_for_lambda = float(np.mean(cost_for_lambda_update))
                    episode_penalized_objective = float(
                        episode_return / max(episode_steps, 1)
                        - np.dot(self.lambdas, episode_cost_for_lambda - cost_limit)
                    )
                else:
                    adjusted_rewards = rewards_array

                advantages, returns = self.compute_gae(adjusted_rewards, values_array)
                advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

                actor_loss_value, critic_loss_value, entropy_value = self.update_policy(
                    np.array(rollout_states, dtype=np.float32),
                    np.array(rollout_actions, dtype=np.float32),
                    np.array(rollout_log_probs, dtype=np.float32),
                    advantages,
                    returns,
                )

                per_rate = (
                    last_info['rates'].astype(np.float32)
                    if isinstance(last_info, dict) and 'rates' in last_info
                    else np.zeros(self.env.K, dtype=np.float32)
                )
                result.append(per_rate)
                fps = (time.perf_counter() - episode_start_time) / max(episode_steps, 1)

                if self.use_lagrangian:
                    lambda_str = ', '.join([f'{l:.3f}' for l in self.lambdas])
                    print(
                        'Total Epi: {0: 5} Steps: {1: 7} Episode Steps: {2: 5} Return: {3: 5.4f} FPS: {4:5.2f} lambda: [{5}]'.format(
                            n_episode, total_steps, episode_steps, episode_return, fps, lambda_str
                        )
                    )
                else:
                    print(
                        'Total Epi: {0: 5} Steps: {1: 7} Episode Steps: {2: 5} Return: {3: 5.4f} FPS: {4:5.2f}'.format(
                            n_episode, total_steps, episode_steps, episode_return, fps
                        )
                    )

                self.return1[n_episode] = episode_return

                if episode_return > max_reward_episode:
                    max_reward_episode = episode_return
                    best_actor_weights = [tf.identity(w) for w in self.actor.model.weights]
                    best_critic_weights = [tf.identity(w) for w in self.critic.model.weights]
                    print(f'Saved best PPO model (Episode {n_episode}, Reward: {max_reward_episode:.4f})')

                if self.use_tensorboard and self.writer:
                    with self.writer.as_default():
                        tf.summary.scalar('Episode/reward', episode_return, step=self.global_episode_count)
                        if self.use_lagrangian and episode_cost_for_log is not None:
                            for k in range(self.env.K):
                                tf.summary.scalar(f'Lagrange/lambda_user_{k}', self.lambdas[k], step=self.global_episode_count)
                                tf.summary.scalar(f'Constraint/episode_cost_user_{k}', episode_cost_for_log[k], step=self.global_episode_count)
                            tf.summary.scalar('Episode/lagrangian_reward', episode_lagrangian_return, step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/lambda_mean', np.mean(self.lambdas), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/lambda_max', np.max(self.lambdas), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/lambda_min', np.min(self.lambdas), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/Jc', episode_jc, step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/JcForLambda', episode_jc_for_lambda, step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/cost_limit', np.mean(self._cost_limit_array()), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/penalized_objective', episode_penalized_objective, step=self.global_episode_count)
                            tf.summary.scalar('Episode/cost_sum', np.sum(episode_cost_for_log), step=self.global_episode_count)
                            tf.summary.scalar('Episode/cost_mean', np.mean(episode_cost_for_log), step=self.global_episode_count)
                        if actor_loss_value is not None:
                            tf.summary.scalar('Training/actor_loss', actor_loss_value, step=self.global_episode_count)
                        if critic_loss_value is not None:
                            tf.summary.scalar('Training/critic_loss', critic_loss_value, step=self.global_episode_count)
                        if entropy_value is not None:
                            tf.summary.scalar('Training/policy_entropy', entropy_value, step=self.global_episode_count)

                if total_steps < num_steps:
                    old_state = self.env.reset()
                episode_start_time = time.perf_counter()
                n_episode += 1
                self.global_episode_count += 1
                episode_steps = 0
                episode_return = 0
                last_info = None

                rollout_states.clear()
                rollout_actions.clear()
                rollout_rewards.clear()
                rollout_values.clear()
                rollout_log_probs.clear()
                rollout_violations.clear()

        result = np.array(result).squeeze()

        if self.restore_best_at_end and best_actor_weights is not None and best_critic_weights is not None:
            print(f'\nTraining finished, restoring best PPO model (best reward: {max_reward_episode:.4f})')
            for variable, weight in zip(self.actor.model.weights, best_actor_weights):
                variable.assign(weight)
            for variable, weight in zip(self.critic.model.weights, best_critic_weights):
                variable.assign(weight)
            return best_actor_weights, best_critic_weights, result

        return self.actor.model.weights, self.critic.model.weights, result

    def train_on_envs(self, envs, steps_per_env=1):
        if len(envs) == 0:
            return self.actor.model.weights, self.critic.model.weights, np.array([])

        if self.use_tensorboard and self.writer is None:
            current_time = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            train_log_dir = 'logs/ppo/' + current_time
            self.writer = tf.summary.create_file_writer(train_log_dir)
            self.writer.set_as_default()
        elif not self.use_tensorboard:
            self.writer = None

        rollout_states = []
        rollout_actions = []
        rollout_rewards = []
        rollout_values = []
        rollout_log_probs = []
        rollout_violations = []
        segment_lengths = []
        result = []
        episode_return = 0.0
        episode_start_time = time.perf_counter()
        last_info = None

        for env in envs:
            self.env = env
            state = env.reset()
            segment_len = 0

            for _ in range(steps_per_env):
                action, raw_action, log_prob = self.actor.sample_action(state)
                value = self.critic.model(np.expand_dims(state, axis=0).astype(np.float32)).numpy()[0, 0]
                action = self._normalize_action_np(action)

                next_state, reward, _, info = self._safe_env_step(action)
                constraint_violation = (
                    info.get('constraint_violations', np.zeros(env.K, dtype=np.float32))
                    if isinstance(info, dict)
                    else np.zeros(env.K, dtype=np.float32)
                )

                rollout_states.append(state.astype(np.float32))
                rollout_actions.append(raw_action.reshape(-1).astype(np.float32))
                rollout_rewards.append(np.float32(reward))
                rollout_values.append(np.float32(value))
                rollout_log_probs.append(np.float32(log_prob))
                rollout_violations.append(constraint_violation.astype(np.float32))

                episode_return += reward
                self.global_total_steps += 1
                segment_len += 1
                state = next_state
                last_info = info

            segment_lengths.append(segment_len)

        rewards_array = np.array(rollout_rewards, dtype=np.float32)
        values_array = np.array(rollout_values, dtype=np.float32)
        violations_array = np.array(rollout_violations, dtype=np.float32)
        episode_cost_for_log = None
        episode_lagrangian_return = float(np.sum(rewards_array))
        episode_jc = 0.0
        episode_jc_for_lambda = 0.0
        episode_penalized_objective = episode_return / max(len(rollout_rewards), 1)

        if self.use_lagrangian:
            episode_cost = np.sum(violations_array, axis=0).astype(np.float32)
            episode_cost_for_lambda = episode_cost / max(len(violations_array), 1)
            lambdas_for_penalty = self.lambdas.copy()
            cost_for_lambda_update = self.update_lagrange_multipliers(episode_cost_for_lambda)
            cost_limit = self._cost_limit_array()
            episode_cost_for_log = episode_cost
            penalties = np.sum(violations_array * lambdas_for_penalty.reshape(1, -1), axis=1).astype(np.float32)
            adjusted_rewards = rewards_array - penalties
            episode_lagrangian_return = float(np.sum(adjusted_rewards))
            episode_jc = float(np.mean(episode_cost_for_lambda))
            episode_jc_for_lambda = float(np.mean(cost_for_lambda_update))
            episode_penalized_objective = float(
                episode_return / max(len(rollout_rewards), 1)
                - np.dot(self.lambdas, episode_cost_for_lambda - cost_limit)
            )
        else:
            adjusted_rewards = rewards_array

        advantages_parts = []
        returns_parts = []
        offset = 0
        for segment_len in segment_lengths:
            end = offset + segment_len
            segment_advantages, segment_returns = self.compute_gae(
                adjusted_rewards[offset:end],
                values_array[offset:end],
            )
            advantages_parts.append(segment_advantages)
            returns_parts.append(segment_returns)
            offset = end

        advantages = np.concatenate(advantages_parts).astype(np.float32)
        returns = np.concatenate(returns_parts).astype(np.float32)
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

        actor_loss_value, critic_loss_value, entropy_value = self.update_policy(
            np.array(rollout_states, dtype=np.float32),
            np.array(rollout_actions, dtype=np.float32),
            np.array(rollout_log_probs, dtype=np.float32),
            advantages,
            returns,
        )

        per_rate = (
            last_info['rates'].astype(np.float32)
            if isinstance(last_info, dict) and 'rates' in last_info
            else np.zeros(self.env.K, dtype=np.float32)
        )
        result.append(per_rate)
        fps = (time.perf_counter() - episode_start_time) / max(len(rollout_rewards), 1)

        if self.use_lagrangian:
            lambda_str = ', '.join([f'{l:.3f}' for l in self.lambdas])
            print(
                'Total Epi: {0: 5} Steps: {1: 7} Batch Datasets: {2: 5} Rollout Steps: {3: 5} Return: {4: 5.4f} FPS: {5:5.2f} lambda: [{6}]'.format(
                    self.global_episode_count,
                    self.global_total_steps,
                    len(envs),
                    len(rollout_rewards),
                    episode_return,
                    fps,
                    lambda_str,
                )
            )
        else:
            print(
                'Total Epi: {0: 5} Steps: {1: 7} Batch Datasets: {2: 5} Rollout Steps: {3: 5} Return: {4: 5.4f} FPS: {5:5.2f}'.format(
                    self.global_episode_count,
                    self.global_total_steps,
                    len(envs),
                    len(rollout_rewards),
                    episode_return,
                    fps,
                )
            )

        if self.global_episode_count < len(self.return1):
            self.return1[self.global_episode_count] = episode_return

        if self.use_tensorboard and self.writer:
            with self.writer.as_default():
                tf.summary.scalar('Episode/reward', episode_return, step=self.global_episode_count)
                if self.use_lagrangian and episode_cost_for_log is not None:
                    for k in range(self.env.K):
                        tf.summary.scalar(f'Lagrange/lambda_user_{k}', self.lambdas[k], step=self.global_episode_count)
                        tf.summary.scalar(f'Constraint/episode_cost_user_{k}', episode_cost_for_log[k], step=self.global_episode_count)
                    tf.summary.scalar('Episode/lagrangian_reward', episode_lagrangian_return, step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/lambda_mean', np.mean(self.lambdas), step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/lambda_max', np.max(self.lambdas), step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/lambda_min', np.min(self.lambdas), step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/Jc', episode_jc, step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/JcForLambda', episode_jc_for_lambda, step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/cost_limit', np.mean(self._cost_limit_array()), step=self.global_episode_count)
                    tf.summary.scalar('Lagrange/penalized_objective', episode_penalized_objective, step=self.global_episode_count)
                    tf.summary.scalar('Episode/cost_sum', np.sum(episode_cost_for_log), step=self.global_episode_count)
                    tf.summary.scalar('Episode/cost_mean', np.mean(episode_cost_for_log), step=self.global_episode_count)
                if actor_loss_value is not None:
                    tf.summary.scalar('Training/actor_loss', actor_loss_value, step=self.global_episode_count)
                if critic_loss_value is not None:
                    tf.summary.scalar('Training/critic_loss', critic_loss_value, step=self.global_episode_count)
                if entropy_value is not None:
                    tf.summary.scalar('Training/policy_entropy', entropy_value, step=self.global_episode_count)

        self.global_episode_count += 1
        return self.actor.model.weights, self.critic.model.weights, np.array(result).squeeze()

    def test(self, eval_env, test_steps=20):
        state = eval_env.reset(deterministic=True)
        rewards = []
        lagrangian_rewards = []
        costs = []
        weighted_costs = []
        rates = []

        for _ in range(test_steps):
            action = self.actor.get_deterministic_action(state)
            action = self._normalize_action_np(action)
            if self.use_lagrangian and self.lambdas is not None:
                next_state, reward, _, info = eval_env.step(action, lambdas=self.lambdas)
            else:
                next_state, reward, _, info = eval_env.step(action)
            rewards.append(reward)
            if isinstance(info, dict) and 'lagrangian_reward' in info:
                lagrangian_rewards.append(float(info['lagrangian_reward']))
            else:
                lagrangian_rewards.append(float(reward))
            if isinstance(info, dict) and 'constraint_violations' in info:
                costs.append(np.sum(info['constraint_violations']))
            if isinstance(info, dict) and 'lagrangian_penalty' in info:
                weighted_costs.append(float(info['lagrangian_penalty']))
            if isinstance(info, dict) and 'rates' in info:
                rates.append(info['rates'].astype(np.float32))
            state = next_state

        ep_ret = np.sum(rewards)
        ep_lagrangian_ret = np.sum(lagrangian_rewards)
        ep_cost = np.sum(costs) if len(costs) > 0 else 0.0
        ep_weighted_cost = np.sum(weighted_costs) if len(weighted_costs) > 0 else 0.0
        ep_len = len(rewards)
        mean_reward = ep_ret / ep_len if ep_len > 0 else 0.0
        mean_lagrangian_reward = ep_lagrangian_ret / ep_len if ep_len > 0 else 0.0
        mean_violation = ep_cost / ep_len if ep_len > 0 else 0.0

        return {
            "ep_ret": ep_ret,
            "ep_lagrangian_ret": ep_lagrangian_ret,
            "ep_cost": ep_cost,
            "ep_weighted_cost": ep_weighted_cost,
            "ep_len": ep_len,
            "mean_reward": mean_reward,
            "mean_lagrangian_reward": mean_lagrangian_reward,
            "mean_violation": mean_violation,
            "rates": np.array(rates, dtype=np.float32),
        }


# Compatibility aliases for DDPG_L/main.py
DDPG = PPO
TD3 = PPO
SAC = PPO
