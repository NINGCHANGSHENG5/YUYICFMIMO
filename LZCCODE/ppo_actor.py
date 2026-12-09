import numpy as np
import tensorflow as tf
from keras.layers import Dense, Input, Lambda, Reshape
from keras.models import Model
from keras.optimizers import Adam


class Actor:
    def __init__(self, state_dim, action_dim, lr, action_bound_range, nb_AP=None, nb_Users=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = lr
        self.max_action = action_bound_range
        self.num_rows = nb_AP if nb_AP is not None else 1
        self.num_cols = nb_Users if nb_Users is not None else action_dim
        self.eps = 1e-6
        self.log_std_min = -5.0
        self.log_std_max = 1.0

        self.model = self._build_model()
        self.adam_optimizer = Adam(learning_rate=self.learning_rate)

    def _build_model(self):
        state = Input(shape=(self.state_dim,))
        x = Dense(256, activation='relu')(state)
        x = Dense(128, activation='relu')(x)

        mean = Dense(self.action_dim)(x)
        mean = Reshape((self.num_rows, self.num_cols))(mean)

        log_std = Dense(self.action_dim)(x)
        log_std = Reshape((self.num_rows, self.num_cols))(log_std)
        log_std = Lambda(
            lambda y: tf.clip_by_value(y, self.log_std_min, self.log_std_max)
        )(log_std)

        return Model(inputs=state, outputs=[mean, log_std])

    def _squash_rows_np(self, raw_action):
        raw_action = np.asarray(raw_action, dtype=np.float32)
        action = 0.5 * (np.tanh(raw_action) + 1.0) * self.max_action
        row_sums = np.sum(action, axis=1, keepdims=True)
        return (action / (row_sums + self.eps)).astype(np.float32)

    def sample_action(self, state):
        state_batch = np.expand_dims(state, axis=0).astype(np.float32)
        mean, log_std = self.model(state_batch)
        mean = mean.numpy()[0]
        log_std = log_std.numpy()[0]
        std = np.exp(log_std)

        raw_action = mean + std * np.random.normal(size=mean.shape).astype(np.float32)
        action = self._squash_rows_np(raw_action)
        log_prob = self.normal_log_prob_np(raw_action, mean, log_std)

        return action, raw_action.astype(np.float32), np.float32(log_prob)

    def get_deterministic_action(self, state):
        state_batch = np.expand_dims(state, axis=0).astype(np.float32)
        mean, _ = self.model(state_batch)
        return self._squash_rows_np(mean.numpy()[0])

    def normal_log_prob_np(self, raw_action, mean, log_std):
        raw_action = np.asarray(raw_action, dtype=np.float32)
        mean = np.asarray(mean, dtype=np.float32)
        log_std = np.asarray(log_std, dtype=np.float32)
        std = np.exp(log_std)
        log_prob = -0.5 * (
            np.square((raw_action - mean) / (std + self.eps))
            + 2.0 * log_std
            + np.log(2.0 * np.pi)
        )
        return float(np.sum(log_prob))

    @tf.function
    def normal_log_prob_tf(self, raw_actions, means, log_stds):
        stds = tf.exp(log_stds)
        log_probs = -0.5 * (
            tf.square((raw_actions - means) / (stds + self.eps))
            + 2.0 * log_stds
            + tf.math.log(2.0 * np.pi)
        )
        return tf.reduce_sum(log_probs, axis=[1, 2])

    @tf.function
    def normal_entropy_tf(self, log_stds):
        entropy = log_stds + 0.5 * tf.math.log(2.0 * np.pi * np.e)
        return tf.reduce_sum(entropy, axis=[1, 2])
