import datetime
import random
import time

import gym
import numpy as np
import tensorflow as tf

from sac_actor import Actor
from sac_critic import Critic
from utils import huber_loss, update_target_variables

if tf.config.experimental.list_physical_devices('GPU'):
    for cur_device in tf.config.experimental.list_physical_devices('GPU'):
        print(cur_device)


class SAC:
    def __init__(
        self,
        env,
        use_tensorboard=True,
        actor_weights=None,
        critic_weights=None,
        max_action=1,
        tow=0.001,
        discount_factor=0.99,
        actor_learning_rate=0.0001,
        critic_learning_rate=0.001,
        alpha_learning_rate=0.00001,
        dtype='float32',
        timestamp=10000,
        max_epsiode_steps=200,
        n_warmup=20,
        replay_buffer=None,
        use_lagrangian=False,
        lambda_lr=0.00001,
        cost_limit=0.0,
        constraint_threshold=None,
        lagrangian_cost_ema_beta=0.9,
        lambda_init=0.1,
        lambda_max=3.0,
        auto_entropy_tuning=True,
        target_entropy=None,
        initial_alpha=0.1,
        restore_best_at_end=False,
        gradient_clip_norm=10.0,
        target_q_clip=300.0,
    ):
        self.max_epsiode_steps = max_epsiode_steps
        self.timestamp = timestamp
        self.n_warmup = n_warmup
        self.dflt_dtype = dtype
        self.tow = tow
        self.gamma = discount_factor
        self.max_action = max_action
        self.min_action = 1e-6
        self.use_tensorboard = use_tensorboard
        self.restore_best_at_end = restore_best_at_end
        self.gradient_clip_norm = gradient_clip_norm
        self.target_q_clip = target_q_clip
        np.random.seed(0)
        random.seed(0)
        tf.random.set_seed(0)

        self.env = env

        if isinstance(self.env, gym.Env):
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
        use_row_normalized_action = True
        self.actor = Actor(
            self.state_dim,
            self.action_dim,
            actor_learning_rate,
            max_action,
            nb_AP=nb_AP,
            nb_Users=nb_Users,
            use_row_normalized_action=use_row_normalized_action,
        )
        self.critic = Critic(self.state_dim, self.action_dim, critic_learning_rate)
        self.cost_critic = Critic(self.state_dim, self.action_dim, critic_learning_rate, output_dim=nb_Users) if use_lagrangian else None

        if actor_weights:
            update_target_variables(self.actor.model.weights, actor_weights, tau=1.0)

        if critic_weights:
            if isinstance(critic_weights, (list, tuple)) and len(critic_weights) == 2:
                update_target_variables(self.critic.q1_model.weights, critic_weights[0], tau=1.0)
                update_target_variables(self.critic.q2_model.weights, critic_weights[1], tau=1.0)

        update_target_variables(self.critic.q1_target.weights, self.critic.q1_model.weights, tau=1.0)
        update_target_variables(self.critic.q2_target.weights, self.critic.q2_model.weights, tau=1.0)
        if self.cost_critic is not None:
            update_target_variables(self.cost_critic.q1_target.weights, self.cost_critic.q1_model.weights, tau=1.0)
            update_target_variables(self.cost_critic.q2_target.weights, self.cost_critic.q2_model.weights, tau=1.0)

        self.auto_entropy_tuning = auto_entropy_tuning
        if self.auto_entropy_tuning:
            if target_entropy is None and use_row_normalized_action and nb_Users is not None:
                self.target_entropy = -float(nb_Users)
            else:
                self.target_entropy = -self.action_dim if target_entropy is None else target_entropy
            self.log_alpha = tf.Variable(np.log(initial_alpha), dtype=tf.float32)
            self.alpha = tf.Variable(initial_alpha, dtype=tf.float32)
            self.alpha_optimizer = tf.keras.optimizers.Adam(learning_rate=alpha_learning_rate)
        else:
            self.alpha = tf.Variable(initial_alpha, dtype=tf.float32)

        self.buffer = replay_buffer
        self.device = '/GPU:0'
        self.return1 = np.zeros(timestamp)

        self.use_lagrangian = use_lagrangian
        self.lambda_lr = lambda_lr
        if constraint_threshold is not None:
            cost_limit = constraint_threshold
        self.cost_limit = cost_limit
        self.constraint_threshold = cost_limit
        self.lagrangian_cost_ema_beta = lagrangian_cost_ema_beta
        self.cost_ema = None
        self.lambda_max = lambda_max
        if self.use_lagrangian:
            if self.lambda_max <= 0:
                raise ValueError("lambda_max must be greater than 0 when use_lagrangian=True.")
            k_dim = env.K if hasattr(env, 'K') else 1
            self.lambdas = np.ones(k_dim, dtype=np.float32) * lambda_init
            self.lambda_history = []
            self.constraint_violations_history = []
            print(f"[Lagrangian SAC] 初始化拉格朗日乘子: λ={self.lambdas}")
            print(f"[Lagrangian SAC] λ学习率={self.lambda_lr}, cost_limit={self.cost_limit}")
        else:
            self.lambdas = None

        self.writer = None
        self.global_total_steps = 0
        self.global_episode_count = 0

    def get_action(self, state, deterministic=False):
        is_single_state = len(state.shape) == 1
        state = np.expand_dims(state, axis=0).astype(np.float32) if is_single_state else state
        action, _ = self.actor.get_action(tf.constant(state), deterministic=deterministic)
        return action.numpy()[0] if is_single_state else action.numpy()

    def _normalize_action_np(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.min_action, self.max_action)
        if self.nb_AP is not None and self.nb_Users is not None:
            original_shape = action.shape
            if action.ndim == 1:
                action = action.reshape(self.nb_AP, self.nb_Users)
                row_sums = np.sum(action, axis=1, keepdims=True)
                return (action / row_sums).astype(np.float32)
            action = action.reshape(-1, self.nb_AP, self.nb_Users)
            row_sums = np.sum(action, axis=2, keepdims=True)
            action = action / row_sums
            return action.reshape(original_shape).astype(np.float32)
        return action

    def _safe_env_step(self, action):
        try:
            if self.use_lagrangian and self.lambdas is not None:
                return self.env.step(action, lambdas=self.lambdas)
            return self.env.step(action)
        except TypeError:
            return self.env.step(action)

    def _buffer_add(self, state, action, reward, next_state, done, violations=None):
        try:
            self.buffer.add_experience(state, action, reward, next_state, done, violations=violations)
        except TypeError:
            self.buffer.add_experience(state, action, reward, next_state, done, constraint_violation=violations)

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

    def train_step(self, states_batch, actions_batch, rewards_batch, next_states_batch, done_batch, violations_batch=None, total_steps=0):
        if self.use_lagrangian and violations_batch is not None:
            violations_batch = violations_batch.astype(np.float32)
            lambdas = self.lambdas.astype(np.float32)
        else:
            cost_dim = self.nb_Users if self.nb_Users is not None else 1
            violations_batch = np.zeros((len(rewards_batch), cost_dim), dtype=np.float32)
            lambdas = np.zeros(cost_dim, dtype=np.float32)

        critic_loss, actor_loss, alpha_loss = self._train_step_body(
            states_batch, actions_batch, next_states_batch, rewards_batch, done_batch, violations_batch, lambdas
        )
        return critic_loss, actor_loss, alpha_loss

    @tf.function
    def _train_step_body(self, states, actions, next_states, rewards, dones, violations, lambdas):
        with tf.device(self.device):
            with tf.GradientTape(persistent=True) as tape:
                next_actions, next_log_probs = self.actor.get_action(next_states, deterministic=False)
                q1_target, q2_target = self.critic.get_target_q_values(next_states, next_actions)
                min_q_target = tf.minimum(q1_target, q2_target)

                target_q = rewards + (1.0 - dones) * self.gamma * (min_q_target - self.alpha * next_log_probs)
                if self.target_q_clip is not None:
                    target_q = tf.clip_by_value(target_q, -self.target_q_clip, self.target_q_clip)
                target_q = tf.stop_gradient(target_q)

                q1, q2 = self.critic.get_q_values(states, actions)
                q1_loss = tf.reduce_mean(huber_loss(q1 - target_q))
                q2_loss = tf.reduce_mean(huber_loss(q2 - target_q))
                critic_loss = q1_loss + q2_loss

            q1_grads = tape.gradient(q1_loss, self.critic.q1_model.trainable_weights)
            if self.gradient_clip_norm is not None:
                q1_grads = [
                    tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                    for g in q1_grads
                ]
            self.critic.q1_optimizer.apply_gradients(zip(q1_grads, self.critic.q1_model.trainable_weights))

            q2_grads = tape.gradient(q2_loss, self.critic.q2_model.trainable_weights)
            if self.gradient_clip_norm is not None:
                q2_grads = [
                    tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                    for g in q2_grads
                ]
            self.critic.q2_optimizer.apply_gradients(zip(q2_grads, self.critic.q2_model.trainable_weights))
            del tape

            if self.use_lagrangian:
                with tf.GradientTape(persistent=True) as cost_tape:
                    next_cost_actions, _ = self.actor.get_action(next_states, deterministic=False)
                    cost_q1_target, cost_q2_target = self.cost_critic.get_target_q_values(next_states, next_cost_actions)
                    cost_q1_target = tf.nn.relu(cost_q1_target)
                    cost_q2_target = tf.nn.relu(cost_q2_target)
                    min_cost_target = tf.minimum(cost_q1_target, cost_q2_target)
                    target_cost_q = violations + (1.0 - dones) * self.gamma * min_cost_target
                    target_cost_q = tf.stop_gradient(target_cost_q)

                    cost_q1, cost_q2 = self.cost_critic.get_q_values(states, actions)
                    cost_q1_loss = tf.reduce_mean(huber_loss(cost_q1 - target_cost_q))
                    cost_q2_loss = tf.reduce_mean(huber_loss(cost_q2 - target_cost_q))
                    cost_critic_loss = cost_q1_loss + cost_q2_loss

                cost_q1_grads = cost_tape.gradient(cost_q1_loss, self.cost_critic.q1_model.trainable_weights)
                if self.gradient_clip_norm is not None:
                    cost_q1_grads = [
                        tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                        for g in cost_q1_grads
                    ]
                self.cost_critic.q1_optimizer.apply_gradients(zip(cost_q1_grads, self.cost_critic.q1_model.trainable_weights))
                cost_q2_grads = cost_tape.gradient(cost_q2_loss, self.cost_critic.q2_model.trainable_weights)
                if self.gradient_clip_norm is not None:
                    cost_q2_grads = [
                        tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                        for g in cost_q2_grads
                    ]
                self.cost_critic.q2_optimizer.apply_gradients(zip(cost_q2_grads, self.cost_critic.q2_model.trainable_weights))
                del cost_tape

            with tf.GradientTape() as tape_actor:
                new_actions, log_probs = self.actor.get_action(states, deterministic=False)
                q1_new, q2_new = self.critic.get_q_values(states, new_actions)
                min_q_new = tf.minimum(q1_new, q2_new)
                if self.use_lagrangian:
                    lambdas = tf.cast(lambdas, tf.float32)
                    cost_q1_new, cost_q2_new = self.cost_critic.get_q_values(states, new_actions)
                    min_cost_q_new = tf.nn.relu(tf.minimum(cost_q1_new, cost_q2_new))
                    cost_penalty = tf.reduce_sum(min_cost_q_new * tf.reshape(lambdas, (1, -1)), axis=1, keepdims=True)
                    actor_loss = tf.reduce_mean(self.alpha * log_probs - min_q_new + cost_penalty)
                else:
                    actor_loss = tf.reduce_mean(self.alpha * log_probs - min_q_new)

            actor_grads = tape_actor.gradient(actor_loss, self.actor.model.trainable_weights)
            if self.gradient_clip_norm is not None:
                actor_grads = [
                    tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                    for g in actor_grads
                ]
            self.actor.adam_optimizer.apply_gradients(zip(actor_grads, self.actor.model.trainable_weights))

            alpha_loss = None
            if self.auto_entropy_tuning:
                with tf.GradientTape() as tape_alpha:
                    alpha_loss = -tf.reduce_mean(self.log_alpha * tf.stop_gradient(log_probs + self.target_entropy))

                alpha_grads = tape_alpha.gradient(alpha_loss, [self.log_alpha])
                if self.gradient_clip_norm is not None:
                    alpha_grads = [
                        tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                        for g in alpha_grads
                    ]
                self.alpha_optimizer.apply_gradients(zip(alpha_grads, [self.log_alpha]))
                self.alpha.assign(tf.exp(self.log_alpha))

            update_target_variables(self.critic.q1_target.weights, self.critic.q1_model.weights, tau=self.tow)
            update_target_variables(self.critic.q2_target.weights, self.critic.q2_model.weights, tau=self.tow)
            if self.use_lagrangian:
                update_target_variables(self.cost_critic.q1_target.weights, self.cost_critic.q1_model.weights, tau=self.tow)
                update_target_variables(self.cost_critic.q2_target.weights, self.cost_critic.q2_model.weights, tau=self.tow)

            return critic_loss, actor_loss, alpha_loss

    def train(self, num_steps=None):
        if num_steps is None:
            num_steps = self.timestamp

        total_steps = 0
        episode_steps = 0
        episode_return = 0
        episode_lagrangian_return = 0
        episode_cost = np.zeros(self.env.K, dtype=np.float32)
        episode_start_time = time.perf_counter()
        n_episode = 0
        result = []

        if self.use_tensorboard and self.writer is None:
            current_time = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            train_log_dir = 'logs/sac/' + current_time
            self.writer = tf.summary.create_file_writer(train_log_dir)
            self.writer.set_as_default()

        old_state = self.env.reset()
        episode_actor_losses = []
        episode_critic_losses = []
        last_info = None
        max_reward_episode = -np.inf
        best_actor_weights = None
        best_critic_q1_weights = None
        best_critic_q2_weights = None
        best_cost_critic_q1_weights = None
        best_cost_critic_q2_weights = None

        while total_steps < num_steps:
            if self.global_total_steps < self.n_warmup:
                action = np.random.uniform(self.min_action, self.max_action, size=self.action_dim).astype(np.float32)
            else:
                action = self.get_action(old_state, deterministic=False)
            action = self._normalize_action_np(action)
            action = action.reshape(self.env.M, self.env.K)

            new_state, reward, done, info = self._safe_env_step(action)
            last_info = info
            violations = info.get('constraint_violations', None) if isinstance(info, dict) else None
            lagrangian_reward = (
                float(info.get('lagrangian_reward', reward))
                if isinstance(info, dict)
                else float(reward)
            )

            episode_steps += 1
            episode_return += reward
            episode_lagrangian_return += lagrangian_reward
            total_steps += 1
            self.global_total_steps += 1
            terminal = bool(done) or episode_steps >= self.max_epsiode_steps or total_steps >= num_steps
            time_limit_reached = (
                isinstance(info, dict)
                and bool(info.get("time_limit_reached", False))
            )
            dataset_switch_terminal = (
                isinstance(info, dict)
                and bool(info.get("dataset_switch_terminal", False))
            )
            true_terminal = bool(done) and (dataset_switch_terminal or not time_limit_reached)
            done_to_store = np.float32(true_terminal)
            if self.use_lagrangian and violations is not None:
                episode_cost += violations.astype(np.float32)

            self._buffer_add(old_state, action, reward, new_state, done_to_store, violations=violations)
            old_state = new_state

            if terminal:
                episode_jc = 0.0
                episode_jc_for_lambda = 0.0
                episode_penalized_objective = episode_return / max(episode_steps, 1)
                if self.use_lagrangian:
                    episode_cost_for_lambda = episode_cost / max(episode_steps, 1)
                    cost_for_lambda_update = self.update_lagrange_multipliers(episode_cost_for_lambda)
                    cost_limit = self._cost_limit_array()
                    episode_jc = float(np.mean(episode_cost_for_lambda))
                    episode_jc_for_lambda = float(np.mean(cost_for_lambda_update))
                    episode_penalized_objective = float(
                        episode_return / max(episode_steps, 1)
                        - np.dot(self.lambdas, episode_cost_for_lambda - cost_limit)
                    )

                per_rate = (
                    last_info['rates'].astype(np.float32)
                    if isinstance(last_info, dict) and 'rates' in last_info
                    else np.zeros(self.env.K, dtype=np.float32)
                )
                result.append(per_rate)
                fps = (time.perf_counter() - episode_start_time) / max(episode_steps, 1)
                print(
                    'Total Epi: {0: 5} Steps: {1: 7} Episode Steps: {2: 5} Return: {3: 5.4f} FPS: {4:5.2f} alpha: {5:.3f}'.format(
                        n_episode, total_steps, episode_steps, episode_return, fps, self.alpha.numpy()
                    )
                )
                self.return1[n_episode] = episode_return

                if self.use_tensorboard and self.writer:
                    with self.writer.as_default():
                        tf.summary.scalar('Episode/reward', episode_return, step=self.global_episode_count)
                        if self.use_lagrangian:
                            tf.summary.scalar('Episode/lagrangian_reward', episode_lagrangian_return, step=self.global_episode_count)
                            tf.summary.scalar('Episode/cost_sum', np.sum(episode_cost), step=self.global_episode_count)
                            tf.summary.scalar('Episode/cost_mean', np.mean(episode_cost), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/Jc', episode_jc, step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/JcForLambda', episode_jc_for_lambda, step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/cost_limit', np.mean(self._cost_limit_array()), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/penalized_objective', episode_penalized_objective, step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/lambda_mean', np.mean(self.lambdas), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/lambda_max', np.max(self.lambdas), step=self.global_episode_count)
                            tf.summary.scalar('Lagrange/lambda_min', np.min(self.lambdas), step=self.global_episode_count)
                        if len(episode_actor_losses) > 0:
                            tf.summary.scalar('Training/actor_loss', np.mean(episode_actor_losses), step=self.global_episode_count)
                        if len(episode_critic_losses) > 0:
                            tf.summary.scalar('Training/critic_loss', np.mean(episode_critic_losses), step=self.global_episode_count)
                        tf.summary.scalar('SAC/alpha', self.alpha, step=self.global_episode_count)

                if episode_return > max_reward_episode:
                    max_reward_episode = episode_return
                    best_actor_weights = [tf.identity(w) for w in self.actor.model.weights]
                    best_critic_q1_weights = [tf.identity(w) for w in self.critic.q1_model.weights]
                    best_critic_q2_weights = [tf.identity(w) for w in self.critic.q2_model.weights]
                    if self.cost_critic is not None:
                        best_cost_critic_q1_weights = [tf.identity(w) for w in self.cost_critic.q1_model.weights]
                        best_cost_critic_q2_weights = [tf.identity(w) for w in self.cost_critic.q2_model.weights]
                    print(f"最佳模型(Episode {n_episode}, Reward: {max_reward_episode:.4f})")

                self.global_episode_count += 1
                n_episode += 1
                episode_steps = 0
                episode_return = 0
                episode_lagrangian_return = 0
                episode_cost = np.zeros(self.env.K, dtype=np.float32)
                episode_actor_losses = []
                episode_critic_losses = []
                last_info = None
                if total_steps < num_steps:
                    old_state = self.env.reset()
                episode_start_time = time.perf_counter()

            if self.global_total_steps < self.n_warmup:
                continue

            batch_result = self.buffer.sample_batch(self.state_dim, self.action_dim)
            if len(batch_result) == 6:
                states_batch, actions_batch, rewards_batch, next_states_batch, done_batch, violations_batch = batch_result
                if not self.use_lagrangian:
                    violations_batch = None
            else:
                states_batch, actions_batch, rewards_batch, next_states_batch, done_batch = batch_result
                violations_batch = None

            critic_loss, actor_loss, alpha_loss = self.train_step(
                states_batch,
                actions_batch,
                rewards_batch,
                next_states_batch,
                done_batch,
                violations_batch=violations_batch,
                total_steps=self.global_total_steps,
            )
            episode_critic_losses.append(float(critic_loss.numpy()))
            episode_actor_losses.append(float(actor_loss.numpy()))

        result = np.array(result).squeeze()
        if self.restore_best_at_end and best_actor_weights is not None and best_critic_q1_weights is not None:
            print(f"\n训练完成，恢复最佳SAC模型(最佳Reward: {max_reward_episode:.4f})")
            update_target_variables(self.actor.model.weights, best_actor_weights, tau=1.0)
            update_target_variables(self.critic.q1_model.weights, best_critic_q1_weights, tau=1.0)
            update_target_variables(self.critic.q2_model.weights, best_critic_q2_weights, tau=1.0)
            update_target_variables(self.critic.q1_target.weights, best_critic_q1_weights, tau=1.0)
            update_target_variables(self.critic.q2_target.weights, best_critic_q2_weights, tau=1.0)
            if self.cost_critic is not None and best_cost_critic_q1_weights is not None:
                update_target_variables(self.cost_critic.q1_model.weights, best_cost_critic_q1_weights, tau=1.0)
                update_target_variables(self.cost_critic.q2_model.weights, best_cost_critic_q2_weights, tau=1.0)
                update_target_variables(self.cost_critic.q1_target.weights, best_cost_critic_q1_weights, tau=1.0)
                update_target_variables(self.cost_critic.q2_target.weights, best_cost_critic_q2_weights, tau=1.0)
        critic_weights = [self.critic.q1_model.weights, self.critic.q2_model.weights]
        return self.actor.model.weights, critic_weights, result

    def test(self, eval_env, test_steps=20):
        """
        测试模型性能（使用确定性策略）
        SB3风格：使用独立的评估环境，不修改训练环境

        Args:
            eval_env: 独立的评估环境实例
            test_steps: 测试步数

        Returns:
            avg_reward: 平均奖励
        """
        state = eval_env.reset(deterministic=True)
        rewards = []
        lagrangian_rewards = []
        costs = []
        weighted_costs = []
        rates = []

        for _ in range(test_steps):
            action = self.get_action(state, deterministic=True)
            action = self._normalize_action_np(action)
            action = action.reshape(eval_env.M, eval_env.K)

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


DDPG = SAC
