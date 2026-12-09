import numpy as np
import tensorflow as tf
import pdb
import time
import matplotlib.pyplot as plt
import scipy.io

from keras.optimizers import Adam, SGD
from keras.layers import Input, Dense, GaussianNoise, Lambda
from keras.models import Model



class Actor():

	def __init__(self, state_dim, action_dim, lr, action_bound_range, nb_AP=None, nb_Users=None):
		self.state_dim = state_dim
		self.action_dim = action_dim
		self.action_bound_range = action_bound_range
		self.lr = lr
		self.nb_AP = nb_AP  # M
		self.nb_Users = nb_Users  # K
		self.model = self.build_model()
		self.target = self.build_model()
		self.adam_optimizer = Adam(learning_rate=lr)
	
	def build_model(self):
		state = Input(shape=(self.state_dim,))
		x = Dense(400, activation='relu')(state)
		x = Dense(300, activation='relu')(x)
		x = Dense(self.action_dim)(x)
		out = Lambda(lambda t: 0.5 * (tf.tanh(t) + 1.0) * self.action_bound_range)(x)

		return Model(inputs=state, outputs=out)
