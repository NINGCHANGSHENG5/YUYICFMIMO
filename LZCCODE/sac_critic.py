from keras import Model, layers
from keras.optimizers import Adam


class Critic:
    def __init__(self, state_dim, action_dim, lr=0.0003, output_dim=1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.output_dim = output_dim
        self.learning_rate = lr

        self.q1_model = self._build_network()
        self.q2_model = self._build_network()

        self.q1_target = self._build_network()
        self.q2_target = self._build_network()

        self.q1_target.set_weights(self.q1_model.get_weights())
        self.q2_target.set_weights(self.q2_model.get_weights())

        self.q1_optimizer = Adam(learning_rate=self.learning_rate)
        self.q2_optimizer = Adam(learning_rate=self.learning_rate)

    def _build_network(self):
        state_input = layers.Input(shape=(self.state_dim,))
        action_input = layers.Input(shape=(self.action_dim,))

        x = layers.Concatenate()([state_input, action_input])
        x = layers.Dense(400, activation='relu')(x)
        x = layers.Dense(300, activation='relu')(x)
        q_value = layers.Dense(self.output_dim, activation='linear')(x)

        return Model(inputs=[state_input, action_input], outputs=q_value)

    def get_q_values(self, states, actions):
        q1 = self.q1_model([states, actions])
        q2 = self.q2_model([states, actions])
        return q1, q2

    def get_target_q_values(self, states, actions):
        q1_target = self.q1_target([states, actions])
        q2_target = self.q2_target([states, actions])
        return q1_target, q2_target
