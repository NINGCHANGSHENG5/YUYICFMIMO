import numpy as np
import pdb
from utils import normalize

class Environment:
	_reported_feasibility_labels = set()

	"""
	SINR foromulas
	(Environment works with numpy objects !)
	
	"""
	def __init__(
		self,
		data,
		nb_AP=10,
		nb_Users=5,
		transmission_power=5.01,
		seed=0,
		sort_users_by_admission_rate=False,
		sort_descending=False,
		state_normalizer=None,
		update_state_normalizer=True,
		normalize_state=True,
		normalize_clip=10.0,
		reward_mode="min",
		dataset_id=None,
		handle_infeasible_users=True,
		log_feasibility=True,
	):
		self.M = nb_AP                  # number of Access Points
		self.K = nb_Users				# number of Users
		self.Pd = transmission_power
		self.state_dim = self.M * self.K + self.K  # BETAA (M*K) + SINR (K)
		self.action_dim = self.M * self.K
		self.observation_shape = (self.state_dim,)
		self.action_space = (self.action_dim, )
		# self.X0 = np.array(data['X0'])
		self.Gammaa = np.array(data['Gammaa'])
		self.BETAA = np.array(data['BETAA'])
		self.Phii_cf = np.array(data['Phii_cf'])
		self.sort_users_by_admission_rate = sort_users_by_admission_rate
		self.sort_descending = sort_descending
		self.user_sort_order = np.arange(self.K, dtype=np.int64)
		self.user_inverse_sort_order = np.arange(self.K, dtype=np.int64)
		self.rng = np.random.default_rng(seed)
		self.initial_ot = self._sample_initial_power()
		self.ot = self.initial_ot.copy()
		self.min_rate = 1.0
		self.reward_mode = reward_mode
		self.dataset_id = dataset_id
		self.handle_infeasible_users = handle_infeasible_users
		self.log_feasibility = log_feasibility

		self.normalize_state = normalize_state
		self.normalize_clip = normalize_clip
		self.update_state_normalizer = update_state_normalizer
		self.state_normalizer = state_normalizer

		# 新增：准入控制 - 计算每个用户的理论上限
		self.use_admission_control = False
		self.compute_rate_upper_bounds()
		self.rate_upper_original_order = self.rate_upper.copy()
		if self.sort_users_by_admission_rate:
			self._sort_users_by_rate_upper()
			self.compute_rate_upper_bounds()
		self._log_feasibility_summary()
		
		
		
	def compute_objective_reward(self, rates, constraint_violations):
		hard_min_rate = np.float32(np.min(rates))
		if self.reward_mode == "min":
			return hard_min_rate, hard_min_rate
		if self.reward_mode == "sum_rate":
			return np.float32(np.sum(rates)), hard_min_rate
		if self.reward_mode == "satisfied_sum_rate":
			satisfied_rates = rates[rates >= self.min_rate]
			return np.float32(np.sum(satisfied_rates)), hard_min_rate
		if self.reward_mode == "qos_violation":
			qos_penalty = -np.mean(np.square(constraint_violations))
			return np.float32(qos_penalty), hard_min_rate
		raise ValueError(f"Unsupported reward_mode: {self.reward_mode}")

	
	def _sort_users_by_rate_upper(self):
		if self.sort_descending:
			sort_order = np.argsort(-self.rate_upper, kind="mergesort")
		else:
			sort_order = np.argsort(self.rate_upper, kind="mergesort")
		self._apply_user_sort_order(sort_order)

	def _apply_user_sort_order(self, sort_order):
		sort_order = np.asarray(sort_order, dtype=np.int64)
		if sort_order.shape[0] != self.K:
			raise ValueError(f"Expected {self.K} sorted user indices, got {sort_order.shape[0]}.")

		self.user_sort_order = sort_order
		self.user_inverse_sort_order = np.empty_like(sort_order)
		self.user_inverse_sort_order[sort_order] = np.arange(self.K, dtype=np.int64)

		self.BETAA = self.BETAA[:, sort_order]
		self.Gammaa = self.Gammaa[:, sort_order]
		if self.Phii_cf.ndim >= 2 and self.Phii_cf.shape[1] == self.K:
			self.Phii_cf = self.Phii_cf[:, sort_order]
		self.initial_ot = self.initial_ot[:, sort_order]
		self.ot = self.ot[:, sort_order]

	def to_original_user_order(self, values):
		values = np.asarray(values)
		return values[self.user_inverse_sort_order]

	def power_to_original_user_order(self, power):
		power = np.asarray(power)
		return power[:, self.user_inverse_sort_order]

	def sinr(self):

		SINR = np.zeros(self.K, dtype='float32')
		R = np.zeros(self.K, dtype='float32')
		PC = np.zeros((self.K, self.K), dtype='float32')
		Othernoise = np.zeros((self.K, self.K), dtype='float32')
		for ii in range(self.K):
			for k in range(self.K):
				PC[ii, k] = sum((np.sqrt(self.ot[:, ii]) * np.sqrt(self.Gammaa[:, ii]) / self.BETAA[:, ii] * self.BETAA[:, k])) * np.dot(
					self.Phii_cf[:, ii], self.Phii_cf[:, k])
				Othernoise[ii, k] = sum((self.ot[:, ii] * self.BETAA[:, k]))
		PC1 = PC * PC
		Othernoise1 = abs(Othernoise)

		for k in range(self.K):
			num = 0
			for m in range(self.M):
				num = num + np.sqrt(self.ot[m, k]) * np.sqrt(self.Gammaa[m, k])
			SINR[k] = self.Pd * num ** 2 / (1 + self.Pd * sum(Othernoise1[:, k]) + self.Pd * sum(PC1[:, k]) - self.Pd * PC1[k, k])
			R[k] = SINR[k]


		return R.astype(np.float32)

	def compute_rate_upper_bounds(self):

		self.rate_upper = np.zeros(self.K, dtype='float32')

		# 保存当前的ot
		ot_original = self.ot.copy()

		for k in range(self.K):
			self.ot = np.zeros((self.M, self.K), dtype='float32')
			# 仅让所有基站以满功率(1.0)服务当前目标用户k
			self.ot[:, k] = 1.0

			# 计算此时的SINR（只有用户k有信号，其他全是0）
			SINR_upper = self.sinr()
			self.rate_upper[k] = np.log2(1 + SINR_upper[k]).astype(np.float32)

		self.ot = ot_original
		self._update_feasibility_targets()

		if self.use_admission_control and np.any(self.outage_users):
			print(f"[准入控制] 检测到 {np.sum(self.outage_users)} 个用户无法满足最小速率:")
			for k in range(self.K):
				if self.outage_users[k]:
					print(f"  - 用户 {k}: R_upper={self.rate_upper[k]:.4f} < R_min={self.min_rate:.4f}")

	def _update_feasibility_targets(self):
		self.feasible_users = (self.rate_upper >= self.min_rate)
		self.outage_users = ~self.feasible_users
		self.infeasible_users = self.outage_users.copy()
		if self.handle_infeasible_users:
			self.constraint_rate_targets = np.minimum(self.rate_upper, self.min_rate).astype(np.float32)
		else:
			self.constraint_rate_targets = np.ones(self.K, dtype=np.float32) * np.float32(self.min_rate)

	def _log_feasibility_summary(self):
		if not self.log_feasibility:
			return
		label = f"data{self.dataset_id}" if self.dataset_id is not None else "env"
		key = (label, self.K, round(float(self.min_rate), 6), bool(self.handle_infeasible_users))
		if key in Environment._reported_feasibility_labels:
			return
		Environment._reported_feasibility_labels.add(key)

		feasible_count = int(np.sum(self.feasible_users))
		infeasible_count = int(np.sum(self.infeasible_users))
		mode = "rate_upper_target" if self.handle_infeasible_users else "raw_min_rate"
		print(
			f"[QoS Feasibility] {label}: feasible={feasible_count}/{self.K}, "
			f"infeasible={infeasible_count}/{self.K}, min_rate={self.min_rate:.4f}, "
			f"constraint_target_mode={mode}"
		)
		if infeasible_count > 0:
			infeasible_indices = np.where(self.infeasible_users)[0]
			details = ", ".join(
				f"user_{idx + 1}(R_upper={self.rate_upper[idx]:.4f}, "
				f"target={self.constraint_rate_targets[idx]:.4f})"
				for idx in infeasible_indices
			)
			print(f"  infeasible_users: {details}")

	def normalize_betaa(self, betaa):
		"""
		BETAA preprocessing: apply log10 before concatenating with SINR.

		Args:
			betaa: BETAA数组，形状 (M, K) 或 (M*K,)
		Returns:
			log10(BETAA)
		"""
		return np.log10(betaa + 1e-15).astype(np.float32)

	def normalize_sinr(self, sinr):
		"""
		SINR preprocessing before concatenating with BETAA.

		Args:
			sinr: SINR数组，形状 (K,)
		Returns:
			raw SINR as float32
		"""
		return np.asarray(sinr, dtype=np.float32)

	def get_normalized_state(self, betaa_flat, sinr_state):
		# State preprocessing is fixed-scale: log10(BETAA) + raw SINR, no running mean/std.
		"""
		构建归一化的状态向量

		Args:
			betaa_flat: 展平的BETAA，形状 (M*K,)
			sinr_state: SINR状态，形状 (K,)
		Returns:
			归一化的状态，形状 (M*K + K,)
		"""
		if self.normalize_state:
			betaa_log = self.normalize_betaa(betaa_flat)
			sinr_raw = self.normalize_sinr(sinr_state)
			state = np.concatenate([betaa_log, sinr_raw]).astype(np.float32)
		else:
			state = np.concatenate([betaa_flat, sinr_state])
		return state.astype(np.float32)

	def _sample_initial_power(self):
		ot = self.rng.uniform(low=0, high=1, size=(self.M, self.K)).astype('float32')
		ot = normalize(ot)
		row_sums = np.sum(ot, axis=1, keepdims=True)
		return ot / (row_sums + 1e-8)

	def reset(self, deterministic=False):
		if deterministic:
			self.ot = self.initial_ot.copy()
		else:
			self.ot = self._sample_initial_power()

		# 返回 BETAA + SINR 组合状态（归一化）
		sinr_state = np.zeros(self.K, dtype=np.float32)
		betaa_flat = self.BETAA.flatten()  # (M*K,)
		state = self.get_normalized_state(betaa_flat, sinr_state)
		return state

	def get_betaa_only_state(self):
		betaa_flat = self.BETAA.flatten()
		sinr_state = np.zeros(self.K, dtype=np.float32)
		return self.get_normalized_state(betaa_flat, sinr_state)


	def step(self, action_t, lambdas=None):
		self.ot = action_t.reshape(self.M, self.K)
		sinr_state = self.sinr()
		betaa_flat = self.BETAA.flatten()
		state_t_pls_1 = self.get_normalized_state(betaa_flat, sinr_state)

		rates = np.log2(1 + sinr_state).astype(np.float32)

		qos_constraint_violations = np.maximum(0, self.min_rate - rates).astype(np.float32)
		constraint_violations = np.maximum(0, self.constraint_rate_targets - rates).astype(np.float32)

		objective_reward, hard_min_rate = self.compute_objective_reward(rates, constraint_violations)
		lagrangian_penalty = np.float32(0.0)
		lagrangian_reward = objective_reward
		if lambdas is not None:
			lambdas_array = np.asarray(lambdas, dtype=np.float32)
			lagrangian_penalty = np.float32(np.dot(lambdas_array, constraint_violations))
			lagrangian_reward = np.float32(objective_reward - lagrangian_penalty)


		done_t = 0.0

		# 返回约束违反信息
		info = {
			'constraint_violations': constraint_violations,
			'train_constraint_violations': constraint_violations,
			'rates': rates,
			'user_sort_order': self.user_sort_order.copy(),
			'rate_upper': self.rate_upper.copy(),
			'constraint_rate_targets': self.constraint_rate_targets.copy(),
			'feasible_users': self.feasible_users.copy(),
			'infeasible_users': self.infeasible_users.copy(),
			'rates_original_order': self.to_original_user_order(rates),
			'constraint_violations_original_order': self.to_original_user_order(constraint_violations),
			'qos_constraint_violations': qos_constraint_violations,
			'raw_qos_constraint_violations': qos_constraint_violations,
			'qos_constraint_violations_original_order': self.to_original_user_order(qos_constraint_violations),
			'constraint_rate_targets_original_order': self.to_original_user_order(self.constraint_rate_targets),
			'power_allocation_original_order': self.power_to_original_user_order(self.ot),
			'objective_reward': objective_reward,
			'hard_min_rate': hard_min_rate,
			'reward_mode': self.reward_mode,
			'mean_violation': np.float32(np.mean(constraint_violations)),
			'max_violation': np.float32(np.max(constraint_violations)),
			'mean_qos_violation': np.float32(np.mean(qos_constraint_violations)),
			'max_qos_violation': np.float32(np.max(qos_constraint_violations)),
			'lagrangian_penalty': lagrangian_penalty,
			'lagrangian_reward': lagrangian_reward,
		}
		if lambdas is not None:
			lambdas = np.asarray(lambdas, dtype=np.float32)
			info['lambdas'] = lambdas.copy()
			info['lambdas_original_order'] = self.to_original_user_order(lambdas)
		return state_t_pls_1, objective_reward, np.float32(done_t), info
