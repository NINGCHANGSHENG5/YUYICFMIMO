import random
import pdb
import numpy as np
import gym


class Replay_Buffer:
	"""
	SB3-style Replay Buffer with pre-allocated NumPy arrays
	Uses circular buffer with pointer for efficient storage and sampling
	"""
	def __init__(self, max_buffer_size, batch_size, state_dim, action_dim, dflt_dtype='float32', store_violations=False, nb_users=5):
		np.random.seed(0)
		random.seed(0)
		self.batch_size = batch_size
		self.max_size = max_buffer_size
		self.ptr = 0  # 当前写入位置
		self.size = 0  # 当前buffer中的样本数
		self.dflt_dtype = dflt_dtype
		self.store_violations = store_violations
		self.nb_users = nb_users

		# 预分配静态NumPy数组
		self.states = np.zeros((max_buffer_size, state_dim), dtype=dflt_dtype)
		self.actions = np.zeros((max_buffer_size, action_dim), dtype=dflt_dtype)
		self.rewards = np.zeros((max_buffer_size, 1), dtype=dflt_dtype)
		self.next_states = np.zeros((max_buffer_size, state_dim), dtype=dflt_dtype)
		self.dones = np.zeros((max_buffer_size, 1), dtype=dflt_dtype)

		if self.store_violations:
			self.violations = np.zeros((max_buffer_size, nb_users), dtype=dflt_dtype)

	def add_experience(self, state, action, reward, next_state, done, violations=None):
		# 直接写入预分配的数组，无需创建新数组
		self.states[self.ptr] = np.array(state).flatten()
		self.actions[self.ptr] = np.array(action).flatten()
		self.rewards[self.ptr] = reward
		self.next_states[self.ptr] = np.array(next_state).flatten()
		self.dones[self.ptr] = done

		if self.store_violations and violations is not None:
			self.violations[self.ptr] = np.array(violations).flatten()

		# 循环覆盖
		self.ptr = (self.ptr + 1) % self.max_size
		self.size = min(self.size + 1, self.max_size)

	def sample_batch(self, state_dim=None, action_dim=None):
		# state_dim和action_dim参数保留用于向后兼容，但不再使用
		# 随机采样索引（直接索引，无需遍历）
		batch_size = min(self.batch_size, self.size)
		indices = np.random.randint(0, self.size, size=batch_size)

		# 直接通过索引获取batch（零拷贝视图）
		states_batch = self.states[indices]
		actions_batch = self.actions[indices]
		rewards_batch = self.rewards[indices]
		next_states_batch = self.next_states[indices]
		done_batch = self.dones[indices]

		if self.store_violations:
			violations_batch = self.violations[indices]
			return states_batch, actions_batch, rewards_batch, next_states_batch, done_batch, violations_batch
		else:
			return states_batch, actions_batch, rewards_batch, next_states_batch, done_batch