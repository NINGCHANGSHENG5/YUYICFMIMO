import numpy as np

from semantic_downlink.algorithms.baselines import uniform_power
from semantic_downlink.simulation.downlink_model import downlink_sinr, lookup_semantic


ACTION_LIMIT = 5.0


def logits_to_power(action, shape):
    logits = np.asarray(action, dtype=float)
    if logits.shape != (np.prod(shape),) or not np.all(np.isfinite(logits)):
        raise ValueError(f"Expected {np.prod(shape)} finite action values")
    logits = np.clip(logits.reshape(shape), -ACTION_LIMIT, ACTION_LIMIT)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


class SemanticPowerEnvironment:
    """A fixed-scenario iterative search, not a time-varying traffic model."""

    def __init__(self, table, *, episode_steps=3, min_similarity=0.9):
        if episode_steps < 1:
            raise ValueError("At least one allocation step is required")
        if not 0 <= min_similarity <= 1:
            raise ValueError("Similarity threshold must be in [0, 1]")
        self.table = table
        self.episode_steps = episode_steps
        self.min_similarity = min_similarity
        self.scenario = None
        self.step_index = episode_steps

    def reset(self, scenario):
        self.scenario = scenario
        self.step_index = 0
        self.power = uniform_power(scenario)
        self.power_shape = self.power.shape
        rho = float(np.asarray(scenario["Pd"]).item())
        self.channel_features = np.concatenate([
            np.log10(np.maximum(rho * np.asarray(scenario[name], dtype=float), 1e-12)).ravel() / 4
            for name in ("BETAA", "Gammaa")
        ])
        self.sinr = downlink_sinr(scenario, self.power)
        return self.observation()

    def observation(self):
        return np.concatenate((
            self.channel_features,
            (self.power * self.power_shape[-1]).ravel(),
            np.log1p(self.sinr),
            [(self.episode_steps - self.step_index) / self.episode_steps],
        )).astype(np.float32)

    def step(self, action):
        if self.step_index >= self.episode_steps:
            raise RuntimeError("Reset the environment before issuing another action")
        self.power = logits_to_power(action, self.power_shape)
        self.sinr = downlink_sinr(self.scenario, self.power)
        self.step_index += 1
        terminal = self.step_index == self.episode_steps
        reward = 0.0
        if terminal:
            scores = lookup_semantic(self.sinr, self.table, self.min_similarity).score
            reward = float(np.nansum(scores))
        return self.observation(), reward, terminal
