from keras.layers import Dense, Input
from keras.models import Model
from keras.optimizers import Adam


class Critic:
    def __init__(self, state_dim, action_dim, lr):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = lr

        self.model = self._build_model()
        self.adam_optimizer = Adam(learning_rate=self.learning_rate)

    def _build_model(self):
        state = Input(shape=(self.state_dim,))
        x = Dense(256, activation='relu')(state)
        x = Dense(128, activation='relu')(x)
        value = Dense(1, activation='linear')(x)
        return Model(inputs=state, outputs=value)
