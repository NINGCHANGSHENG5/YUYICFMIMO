import numpy as np
import tensorflow as tf
from keras import Model, layers
from keras.optimizers import Adam


class Actor:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr,
        action_bound_range,
        nb_AP=None,
        nb_Users=None,
        use_row_normalized_action=False,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = action_bound_range
        self.learning_rate = lr
        self.nb_AP = nb_AP
        self.nb_Users = nb_Users
        self.use_row_normalized_action = use_row_normalized_action

        self.model = self._build_network()
        self.adam_optimizer = Adam(learning_rate=self.learning_rate)

    def _build_network(self):
        state_input = layers.Input(shape=(self.state_dim,))
        x = layers.Dense(400, activation='relu')(state_input)
        x = layers.Dense(300, activation='relu')(x)

        if self.use_row_normalized_action and self.nb_AP is not None and self.nb_Users is not None:
            mean = layers.Dense(self.action_dim)(x)
            mean = layers.Lambda(lambda t: 0.5 * (tf.tanh(t) + 1.0) * self.max_action)(mean)

            log_std = layers.Dense(self.action_dim, activation='tanh')(x)
            log_std = layers.Lambda(lambda t: t * 2.0)(log_std)
        else:
            mean = layers.Dense(self.action_dim)(x)
            mean = layers.Lambda(lambda t: 0.5 * (tf.tanh(t) + 1.0) * self.max_action)(mean)

            log_std = layers.Dense(self.action_dim, activation='tanh')(x)
            log_std = layers.Lambda(lambda t: t * 2.0)(log_std)

        return Model(inputs=state_input, outputs=[mean, log_std])

    def get_action(self, state, deterministic=False):
        mean, log_std = self.model(state)

        if deterministic:
            return mean, None

        std = tf.exp(log_std)
        eps = tf.random.normal(shape=mean.shape)
        action_raw = mean + std * eps
        log_prob = self._compute_log_prob(mean, log_std, action_raw)

        if self.use_row_normalized_action and self.nb_AP is not None and self.nb_Users is not None:
            batch_size = tf.shape(action_raw)[0]
            squashed = 0.5 * (tf.tanh(action_raw) + 1.0) * self.max_action
            action_rows = tf.reshape(squashed, [batch_size, self.nb_AP, self.nb_Users])
            row_sums = tf.reduce_sum(action_rows, axis=-1, keepdims=True)
            action_rows = action_rows / (row_sums + 1e-6)
            action = tf.reshape(action_rows, [batch_size, self.action_dim])
            log_prob = log_prob - tf.reduce_sum(
                tf.math.log(0.5 * self.max_action * (1.0 - tf.square(tf.tanh(action_raw))) + 1e-6),
                axis=1,
                keepdims=True,
            )
        else:
            action = 0.5 * (tf.tanh(action_raw) + 1.0) * self.max_action
            log_prob = log_prob - tf.reduce_sum(
                tf.math.log(0.5 * self.max_action * (1.0 - tf.square(tf.tanh(action_raw))) + 1e-6),
                axis=1,
                keepdims=True,
            )

        return action, log_prob

    def _compute_log_prob(self, mean, log_std, action):
        std = tf.exp(log_std)
        log_prob = -0.5 * (
            tf.reduce_sum(((action - mean) / (std + 1e-6)) ** 2, axis=1, keepdims=True)
            + tf.reduce_sum(2 * log_std, axis=1, keepdims=True)
            + self.action_dim * tf.math.log(2 * np.pi)
        )
        return log_prob
