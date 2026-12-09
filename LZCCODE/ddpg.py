import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import datetime
import pdb
import gym
import cProfile
import pstats
import random
import time
import scipy.io as sio
from collections import deque
from keras.losses import MeanSquaredError
#from sklearn.preprocessing import StandardScaler
from actor import Actor
from gnn_actor import GNNActor
from critic import Critic
from buffer import Replay_Buffer
from utils import huber_loss, update_target_variables, normalize

if tf.config.experimental.list_physical_devices('GPU'):
    for cur_device in tf.config.experimental.list_physical_devices("GPU"):
        print(cur_device)
#        tf.config.experimental.set_memory_growth(cur_device, enable=True)


class DDPG:
    def __init__(self, env, use_tensorboard=True,
                 actor_weights=None,
                 critic_weights=None,
                 max_action=1,
                 tow=0.001,
                 discount_factor=0.99,
                 actor_learning_rate=0.00001,
                 critic_learning_rate=0.00001,
                 dtype='float32',
                 timestamp=10000,
                 max_epsiode_steps=200,
                 n_warmup=300,
                 sigma=0.1,
                 sigma_final=0.0,
                 sigma_decay=5e-4,
                 replay_buffer=None,
                 use_lagrangian=True,
                 lambda_lr=0.0001,
                 cost_limit=0.0,
                 lagrangian_cost_ema_beta=0.9,
                 lambda_init=0.1,
                 lambda_max=10.0,
                 restore_best_at_end=False,
                 gradient_clip_norm=10.0,
                 target_q_clip=300.0,
                 actor_arch="mlp"):

        self.max_epsiode_steps = max_epsiode_steps
        self.timestamp = timestamp
        self.n_warmup = n_warmup
        self.dflt_dtype = dtype
        #self.max_buffer_size = max_buffer_size
        #self.batch_size = batch_size
        self.initial_sigma = sigma
        self.sigma = sigma
        self.sigma_final = sigma_final
        self.sigma_decay = sigma_decay
        self.tow = tow
        self.gamma = discount_factor
        self.max_action = max_action
        self.min_action = 1e-6
        self.use_tensorboard = use_tensorboard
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
            nb_AP = env.M
            nb_Users = env.K

        self.nb_AP = nb_AP
        self.nb_Users = nb_Users
        self.actor_arch = actor_arch.lower()
        if self.actor_arch == "gnn":
            self.actor = GNNActor(
                self.state_dim,
                self.action_dim,
                actor_learning_rate,
                max_action,
                nb_AP=nb_AP,
                nb_Users=nb_Users,
            )
        elif self.actor_arch == "mlp":
            self.actor = Actor(self.state_dim, self.action_dim, actor_learning_rate, max_action, nb_AP=nb_AP, nb_Users=nb_Users)
        else:
            raise ValueError(f"Unsupported actor_arch: {actor_arch}")
        self.critic = Critic(self.state_dim, self.action_dim, critic_learning_rate)
        self.cost_critic = Critic(self.state_dim, self.action_dim, critic_learning_rate, output_dim=nb_Users) if use_lagrangian else None

        if actor_weights:
            update_target_variables(self.actor.model.weights, actor_weights, tau=1.0)
        if critic_weights:
            update_target_variables(self.critic.model.weights, critic_weights, tau=1.0)

        update_target_variables(self.actor.target.weights, self.actor.model.weights, tau=1.0)
        update_target_variables(self.critic.target.weights, self.critic.model.weights, tau=1.0)
        if self.cost_critic is not None:
            update_target_variables(self.cost_critic.target.weights, self.cost_critic.model.weights, tau=1.0)

        #self.buffer = Replay_Buffer(self.max_buffer_size, self.batch_size, self.dflt_dtype)
        self.buffer = replay_buffer
        self.device = '/GPU:0'
        self.return1 = np.zeros(timestamp)

        # 鎷夋牸鏈楁棩鍙傛暟
        self.use_lagrangian = use_lagrangian
        self.lambda_lr = lambda_lr
        self.cost_limit = cost_limit
        self.lagrangian_cost_ema_beta = lagrangian_cost_ema_beta
        self.cost_ema = None
        self.lambda_max = lambda_max
        self.restore_best_at_end = restore_best_at_end
        self.gradient_clip_norm = gradient_clip_norm
        self.target_q_clip = target_q_clip
        if self.use_lagrangian:
            if self.lambda_max <= 0:
                raise ValueError("lambda_max must be greater than 0 when use_lagrangian=True.")
            self.lambdas = np.ones(env.K, dtype=np.float32) * lambda_init
            print(f"[Lagrangian DDPG] lambdas={self.lambdas}")
            print(f"[Lagrangian DDPG] lambda_lr={self.lambda_lr}, cost_limit={self.cost_limit}")
        else:
            self.lambdas = None

        self.writer = None

        # 鍏ㄥ眬璁粌姝ユ暟杩借釜锛堣法鏁版嵁闆嗚繛缁褰曪級
        self.global_total_steps = 0
        self.global_episode_count = 0

        # if replay_buffer is None:
        #     self.buffer = Replay_Buffer(self.max_buffer_size, self.batch_size, self.dflt_dtype)
        # else:
        #     self.buffer = replay_buffer

    def _scale_action(self, raw_action):
        return self._normalize_action_tf(raw_action)

    def _normalize_action_tf(self, action):
        action = tf.clip_by_value(action, self.min_action, self.max_action)
        if self.nb_AP is not None and self.nb_Users is not None:
            batch_size = tf.shape(action)[0]
            action = tf.reshape(action, [batch_size, self.nb_AP, self.nb_Users])
            row_sums = tf.reduce_sum(action, axis=-1, keepdims=True)
            action = action / row_sums
            action = tf.reshape(action, [batch_size, self.action_dim])
        return action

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

    def get_action(self, state):
        is_single_state = len(state.shape) == 1
        state = np.expand_dims(state, axis=0).astype(np.float32) if is_single_state else state
        action = self._get_action_body(tf.constant(state), self.sigma)
        return action.numpy()[0] if is_single_state else action.numpy()

    def _safe_env_step(self, action):
        try:
            if self.use_lagrangian and self.lambdas is not None:
                return self.env.step(action, lambdas=self.lambdas)
            return self.env.step(action)
        except TypeError:
            return self.env.step(action)

    def _cost_limit_array(self):
        if self.nb_Users is None:
            return np.asarray([self.cost_limit], dtype=np.float32)
        if np.isscalar(self.cost_limit):
            return np.ones(self.nb_Users, dtype=np.float32) * np.float32(self.cost_limit)
        cost_limit = np.asarray(self.cost_limit, dtype=np.float32).flatten()
        if cost_limit.shape[0] != self.nb_Users:
            raise ValueError(f"cost_limit must be scalar or have length {self.nb_Users}.")
        return cost_limit

    @tf.function
    def _get_action_body(self, state, sigma):
        with tf.device(self.device):
            action = self.actor.model(state)
            action = self._normalize_action_tf(action)
            action += tf.random.normal(shape=action.shape, mean=0, stddev=sigma, dtype=tf.float32)
            return self._normalize_action_tf(action)

    def train_step(self, states_batch, actions_batch, rewards_batch, next_states_batch, done_batch, violations_batch=None):
        if self.use_lagrangian and violations_batch is not None:
            violations_batch = violations_batch.astype(np.float32)
            lambdas = self.lambdas.astype(np.float32)
        else:
            cost_dim = self.nb_Users if self.nb_Users is not None else 1
            violations_batch = np.zeros((len(rewards_batch), cost_dim), dtype=np.float32)
            lambdas = np.zeros(cost_dim, dtype=np.float32)
        actor_loss, critic_loss, td_error = self._train_step_body(
            states_batch, actions_batch, next_states_batch, rewards_batch, done_batch, violations_batch, lambdas)

        # 涓嶅湪杩欓噷璁板綍TensorBoard锛屾敼涓哄湪episode缁撴潫鏃惰锟?
        return actor_loss, critic_loss, td_error

    @tf.function
    def _train_step_body(self, states, actions, next_states, rewards, dones, violations, lambdas):
        with tf.device(self.device):
            with tf.GradientTape() as tape:
                td_errors = self._compute_td_error_body(states, actions, next_states, rewards, dones)
                critic_loss = tf.reduce_mean(huber_loss(td_errors))
            critic_grad = tape.gradient(critic_loss, self.critic.model.trainable_weights)
            if self.gradient_clip_norm is not None:
                critic_grad = [
                    tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                    for g in critic_grad
                ]
            self.critic.adam_optimizer.apply_gradients(zip(critic_grad, self.critic.model.trainable_weights))

            if self.use_lagrangian:
                with tf.GradientTape() as tape:
                    cost_td_errors = self._compute_cost_td_error_body(states, actions, next_states, violations, dones)
                    cost_critic_loss = tf.reduce_mean(huber_loss(cost_td_errors))
                cost_critic_grad = tape.gradient(cost_critic_loss, self.cost_critic.model.trainable_weights)
                if self.gradient_clip_norm is not None:
                    cost_critic_grad = [
                        tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                        for g in cost_critic_grad
                    ]
                self.cost_critic.adam_optimizer.apply_gradients(zip(cost_critic_grad, self.cost_critic.model.trainable_weights))

            with tf.GradientTape() as tape:
                policy_action = self._scale_action(self.actor.model(states))
                reward_q = self.critic.model([states, policy_action])
                if self.use_lagrangian:
                    lambdas = tf.cast(lambdas, tf.float32)
                    cost_q = tf.nn.relu(self.cost_critic.model([states, policy_action]))
                    cost_penalty = tf.reduce_sum(cost_q * tf.reshape(lambdas, (1, -1)), axis=1, keepdims=True)
                    actor_loss = tf.reduce_mean(-reward_q + cost_penalty)
                else:
                    actor_loss = -tf.reduce_mean(reward_q)
            actor_grad = tape.gradient(actor_loss, self.actor.model.trainable_variables)
            if self.gradient_clip_norm is not None:
                actor_grad = [
                    tf.clip_by_norm(g, self.gradient_clip_norm) if g is not None else g
                    for g in actor_grad
                ]
            self.actor.adam_optimizer.apply_gradients(zip(actor_grad, self.actor.model.trainable_variables))

            update_target_variables(self.actor.target.weights, self.actor.model.weights, tau=self.tow)
            update_target_variables(self.critic.target.weights, self.critic.model.weights, tau=self.tow)
            if self.use_lagrangian:
                update_target_variables(self.cost_critic.target.weights, self.cost_critic.model.weights, tau=self.tow)

            return actor_loss, critic_loss, td_errors

    @tf.function
    def _compute_td_error_body(self, states, actions, next_states, rewards, dones):
        with tf.device(self.device):
            dones = tf.cast(dones, tf.float32)
            not_dones = 1. - dones
            rewards = tf.cast(rewards, tf.float32)
            next_states = tf.cast(next_states, tf.float32)
            target_actions = self._scale_action(self.actor.target(next_states))
            target_actions = tf.clip_by_value(target_actions, self.min_action, self.max_action)
            target_Q = self.critic.target([next_states, target_actions])
            target_Q = rewards + (not_dones * self.gamma * target_Q)
            if self.target_q_clip is not None:
                target_Q = tf.clip_by_value(target_Q, -self.target_q_clip, self.target_q_clip)
            target_Q = tf.stop_gradient(target_Q)
            current_Q = self.critic.model([states, actions])
            td_errors = target_Q - current_Q
        return td_errors

    @tf.function
    def _compute_cost_td_error_body(self, states, actions, next_states, violations, dones):
        with tf.device(self.device):
            dones = tf.cast(dones, tf.float32)
            not_dones = 1. - dones
            violations = tf.cast(violations, tf.float32)
            next_states = tf.cast(next_states, tf.float32)
            target_actions = self._scale_action(self.actor.target(next_states))
            target_actions = tf.clip_by_value(target_actions, self.min_action, self.max_action)
            target_cost_Q = tf.nn.relu(self.cost_critic.target([next_states, target_actions]))
            target_cost_Q = violations + (not_dones * self.gamma * target_cost_Q)
            target_cost_Q = tf.stop_gradient(target_cost_Q)
            current_cost_Q = self.cost_critic.model([states, actions])
            cost_td_errors = target_cost_Q - current_cost_Q
        return cost_td_errors

    def train(self, num_steps=None):

        if num_steps is None:
            num_steps = self.timestamp

        total_steps = 0
        episode_steps = 0
        episode_return = 0
        episode_cost = np.zeros(self.env.K, dtype=np.float32)
        episode_start_time = time.perf_counter()
        n_episode = 0
        Result = []

        # 鍙湪绗竴娆¤皟鐢ㄦ椂鍒涘缓TensorBoard writer
        if self.use_tensorboard and self.writer is None:
            current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            train_log_dir = 'logs/ddpg/' + current_time
            self.writer = tf.summary.create_file_writer(train_log_dir)
            self.writer.set_as_default()
            print(f"[TensorBoard] 鏃ュ織淇濆瓨 {train_log_dir}")

        old_state = self.env.reset()
        max_reward_episode = 0
        start_state = old_state
        last_start = old_state
        fps = 0
        # 淇濆瓨鏈€浣虫ā鍨嬬殑鏉冮噸
        best_actor_weights = None
        best_critic_weights = None
        best_cost_critic_weights = None

        # 绱Н姣忎釜episode鐨刲oss鐢ㄤ簬璁板綍
        episode_actor_losses = []
        episode_critic_losses = []
        episode_td_abs_errors = []
        last_info = None

        while total_steps < num_steps:
            # ========== 闃舵1锛氭敹闆嗘暟鎹紙鏃犳搴︽洿鏂帮級==========
            episode_steps_collected = 0

            while episode_steps_collected < self.max_epsiode_steps and total_steps < num_steps:
                action = self.get_action(old_state)
                if self.global_total_steps < self.n_warmup:
                    action += np.random.normal(0, 0.2, size=action.shape)

                action = self._normalize_action_np(action)

                action = action.reshape(self.env.M, self.env.K)
                new_state, reward, done, info = self._safe_env_step(action)
                last_info = info
                episode_steps += 1
                episode_steps_collected += 1
                episode_return += reward
                total_steps += 1
                self.global_total_steps += 1
                terminal = bool(done) or episode_steps_collected >= self.max_epsiode_steps or total_steps >= num_steps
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

                if self.use_lagrangian and 'constraint_violations' in info:
                    violations = info['constraint_violations']
                    episode_cost += violations.astype(np.float32)
                    # lagrangian_penalty = float(np.dot(self.lambdas, violations))
                    # lagrangian_reward = float(reward - lagrangian_penalty)
                    self.buffer.add_experience(
                        old_state, action, reward, new_state, done_to_store, violations=violations
                    )
                else:
                    self.buffer.add_experience(old_state, action, reward, new_state, done_to_store)

                if self.global_total_steps >= self.n_warmup:
                    batch_result = self.buffer.sample_batch(self.state_dim, self.action_dim)

                    if len(batch_result) == 6:
                        states_batch, actions_batch, rewards_batch, next_states_batch, done_batch, violations_batch = batch_result
                        if not self.use_lagrangian:
                            violations_batch = None
                    else:
                        states_batch, actions_batch, rewards_batch, next_states_batch, done_batch = batch_result
                        violations_batch = None

                    actor_loss, critic_loss, td_error = self.train_step(
                        states_batch, actions_batch, rewards_batch, next_states_batch, done_batch, violations_batch
                    )

                    if actor_loss is not None:
                        episode_actor_losses.append(float(actor_loss.numpy()))
                    episode_critic_losses.append(float(critic_loss.numpy()))
                    episode_td_abs_errors.append(float(tf.reduce_mean(tf.abs(td_error)).numpy()))

                old_state = new_state

                if terminal:
                    break

            # Episode缁撴潫
            self.sigma = max(self.sigma_final, self.sigma - self.sigma_decay)
            per_rate = (
                last_info['rates'].astype(np.float32)
                if last_info is not None
                else np.zeros(self.env.K, dtype=np.float32)
            )
            Result.append(per_rate)
            fps = (time.perf_counter() - episode_start_time) / episode_steps
            print("Total Epi: {0: 5} Steps: {1: 7} Episode Steps: {2: 5} Return: {3: 5.4f} FPS: {4:5.2f}".format(
                n_episode, total_steps, episode_steps, episode_return, fps))
            self.return1[n_episode] = episode_return

            episode_jc = 0.0
            episode_jc_for_lambda = 0.0
            episode_penalized_objective = episode_return / max(episode_steps, 1)
            if self.use_lagrangian:
                episode_cost_for_lambda = episode_cost / max(episode_steps, 1)
                cost_limit = self._cost_limit_array()
                if self.cost_ema is None:
                    self.cost_ema = episode_cost_for_lambda.astype(np.float32)
                else:
                    beta = float(self.lagrangian_cost_ema_beta)
                    self.cost_ema = (
                        beta * self.cost_ema
                        + (1.0 - beta) * episode_cost_for_lambda
                    ).astype(np.float32)
                cost_for_lambda_update = self.cost_ema
                self.lambdas = np.clip(
                    self.lambdas + self.lambda_lr * (cost_for_lambda_update - cost_limit),
                    0.0,
                    self.lambda_max
                ).astype(np.float32)
                episode_jc = float(np.mean(episode_cost_for_lambda))
                episode_jc_for_lambda = float(np.mean(cost_for_lambda_update))
                episode_penalized_objective = float(
                    episode_return / max(episode_steps, 1)
                    - np.dot(self.lambdas, episode_cost_for_lambda - cost_limit)
                )

            if episode_return > max_reward_episode:
                max_reward_episode = episode_return
                best_actor_weights = [tf.identity(w) for w in self.actor.model.weights]
                best_critic_weights = [tf.identity(w) for w in self.critic.model.weights]
                if self.cost_critic is not None:
                    best_cost_critic_weights = [tf.identity(w) for w in self.cost_critic.model.weights]
                print(f"最佳模型(Episode {n_episode}, Reward: {max_reward_episode:.4f})")


            # Episode缁撴潫鍚庤褰曞埌TensorBoard
            if total_steps < num_steps:
                old_state = self.env.reset()
            episode_start_time = time.perf_counter()
            if self.use_tensorboard and self.writer:
                with self.writer.as_default():
                    tf.summary.scalar('Episode/reward', episode_return, step=self.global_episode_count)
                    if self.use_lagrangian:
                        tf.summary.scalar('Episode/cost_sum', np.sum(episode_cost), step=self.global_episode_count)
                        tf.summary.scalar('Episode/cost_mean', np.mean(episode_cost), step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/Jc', episode_jc, step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/JcForLambda', episode_jc_for_lambda, step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/cost_limit', np.mean(self._cost_limit_array()), step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/penalized_objective', episode_penalized_objective, step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/lambda_mean', np.mean(self.lambdas), step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/lambda_max', np.max(self.lambdas), step=self.global_episode_count)
                        tf.summary.scalar('Lagrange/lambda_min', np.min(self.lambdas), step=self.global_episode_count)
                    # 璁板綍episode骞冲潎loss
                    if len(episode_actor_losses) > 0:
                        tf.summary.scalar('Training/actor_loss', np.mean(episode_actor_losses), step=self.global_episode_count)
                    if len(episode_critic_losses) > 0:
                        tf.summary.scalar('Training/critic_loss', np.mean(episode_critic_losses), step=self.global_episode_count)
                    if len(episode_td_abs_errors) > 0:
                        tf.summary.scalar('Training/td_error_abs', np.mean(episode_td_abs_errors), step=self.global_episode_count)

            # 娓呯┖loss绱Н
            episode_actor_losses = []
            episode_critic_losses = []
            episode_td_abs_errors = []
            last_info = None

            n_episode += 1
            self.global_episode_count += 1
            episode_steps = 0
            episode_return = 0
            episode_cost = np.zeros(self.env.K, dtype=np.float32)

        Result = np.array(Result).squeeze()
        if self.restore_best_at_end and best_actor_weights is not None and best_critic_weights is not None:
            print(f"\n璁粌瀹屾垚锛佹仮澶嶆渶浣虫ā锟?(鏈€浣砇eward: {max_reward_episode:.4f})")
            update_target_variables(self.actor.model.weights, best_actor_weights, tau=1.0)
            update_target_variables(self.critic.model.weights, best_critic_weights, tau=1.0)
            update_target_variables(self.actor.target.weights, best_actor_weights, tau=1.0)
            update_target_variables(self.critic.target.weights, best_critic_weights, tau=1.0)
            if self.cost_critic is not None and best_cost_critic_weights is not None:
                update_target_variables(self.cost_critic.model.weights, best_cost_critic_weights, tau=1.0)
                update_target_variables(self.cost_critic.target.weights, best_cost_critic_weights, tau=1.0)
            return best_actor_weights, best_critic_weights, Result

        # 濡傛灉鏈変繚瀛樼殑鏈€浣虫ā鍨嬶紝鎭㈠鏈€浣虫ā鍨嬬殑鏉冮噸
        # if best_actor_weights is not None and best_critic_weights is not None:
        #     print(f"\n璁粌瀹屾垚锛佹仮澶嶆渶浣虫ā锟?(鏈€浣砇eward: {max_reward_episode:.4f})")
        #     update_target_variables(self.actor.model.weights, best_actor_weights, tau=1.0)
        #     update_target_variables(self.critic.model.weights, best_critic_weights, tau=1.0)
        #     # 鍚屾椂鏇存柊target缃戠粶
        #     update_target_variables(self.actor.target.weights, best_actor_weights, tau=1.0)
        #     update_target_variables(self.critic.target.weights, best_critic_weights, tau=1.0)
        #     return best_actor_weights, best_critic_weights, Result
        # else:
        return self.actor.model.weights, self.critic.model.weights, Result


    def test(self, eval_env, test_steps=20):
        """
        娴嬭瘯妯″瀷鎬ц兘锛堜笉浣跨敤鎺㈢储鍣０锛屼娇鐢ㄧ‘瀹氭€х瓥鐣ワ級
        SB3椋庢牸锛氫娇鐢ㄧ嫭绔嬬殑璇勪及鐜锛屼笉淇敼璁粌鐜

        Args:
            eval_env: 鐙珛鐨勮瘎浼扮幆澧冨疄锟?
            test_steps: 娴嬭瘯姝ユ暟

        Returns:
            avg_reward: 骞冲潎濂栧姳锛堜笌璁粌鏃剁殑濂栧姳璁＄畻涓€鑷达級
        """
        # if hasattr(eval_env, "get_betaa_only_state"):
        #     state = eval_env.get_betaa_only_state()
        # else:
        state = eval_env.reset(deterministic=True)
        rewards = []  # 瀛樺偍姣忎竴姝ョ殑濂栧姳
        violations = []
        rates = []

        for step in range(test_steps):
            # 浣跨敤纭畾鎬х瓥鐣ワ紙sigma=0锛屼笉娣诲姞鍣０锟?
            is_single_state = len(state.shape) == 1
            state_expanded = np.expand_dims(state, axis=0).astype(np.float32) if is_single_state else state
            raw_action = self.actor.model(tf.constant(state_expanded))
            action = self._scale_action(raw_action).numpy()
            if is_single_state:
                action = action[0]
            action = self._normalize_action_np(action)

            next_state, reward, done, info = eval_env.step(action)

            # 鐩存帴浣跨敤鐜杩斿洖鐨勫鍔憋紙涓庤缁冩椂涓€鑷达級
            rewards.append(reward)
            if 'constraint_violations' in info:
                violations.append(np.sum(info['constraint_violations']))
            if 'rates' in info:
                rates.append(info['rates'].astype(np.float32))

            state = next_state

        ep_ret = np.sum(rewards)
        ep_cost = np.sum(violations) if len(violations) > 0 else 0.0
        ep_len = len(rewards)
        mean_reward = ep_ret / ep_len if ep_len > 0 else 0.0
        mean_violation = ep_cost / ep_len if ep_len > 0 else 0.0

        return {
            "ep_ret": ep_ret,
            "ep_cost": ep_cost,
            "ep_len": ep_len,
            "mean_reward": mean_reward,
            "mean_violation": mean_violation,
            "rates": np.array(rates, dtype=np.float32),
        }
