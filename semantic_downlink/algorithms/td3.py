from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(input_size, output_size, hidden_size):
    return nn.Sequential(
        nn.Linear(input_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, output_size),
    )


class ReplayBuffer:
    def __init__(self, state_size, action_size, capacity):
        self.states = np.empty((capacity, state_size), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty((capacity, action_size), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.terminals = np.empty_like(self.rewards)
        self.capacity = capacity
        self.position = 0
        self.size = 0

    def add(self, state, action, reward, next_state, terminal):
        index = self.position
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index, 0] = reward
        self.next_states[index] = next_state
        self.terminals[index, 0] = terminal
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, rng):
        if count > self.size or count < 1:
            raise ValueError("Replay buffer has too few transitions")
        indices = rng.integers(self.size, size=count)
        return tuple(torch.from_numpy(values[indices]) for values in (
            self.states, self.actions, self.rewards, self.next_states, self.terminals,
        ))


class TD3:
    def __init__(self, state_size, action_size, action_limit, *, hidden_size=128):
        self.actor = mlp(state_size, action_size, hidden_size)
        self.critics = nn.ModuleList(mlp(state_size + action_size, 1, hidden_size) for _ in range(2))
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critics_target = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=3e-4)
        self.action_limit = action_limit
        self.discount = 0.99
        self.target_rate = 0.005
        self.policy_delay = 2
        self.update_count = 0

    def actor_action(self, actor, states):
        return self.action_limit * torch.tanh(actor(states))

    @torch.no_grad()
    def act(self, state):
        return self.actor_action(self.actor, torch.from_numpy(state)).numpy()

    def update(self, batch):
        self.update_count += 1
        states, actions, rewards, next_states, terminals = batch
        with torch.no_grad():
            smoothing = (0.2 * self.action_limit * torch.randn_like(actions)).clamp(
                -0.5 * self.action_limit, 0.5 * self.action_limit
            )
            next_actions = (self.actor_action(self.actor_target, next_states) + smoothing).clamp(
                -self.action_limit, self.action_limit
            )
            target_inputs = torch.cat((next_states, next_actions / self.action_limit), dim=-1)
            target_values = torch.minimum(*(critic(target_inputs) for critic in self.critics_target))
            target = rewards + (1 - terminals) * self.discount * target_values

        critic_inputs = torch.cat((states, actions / self.action_limit), dim=-1)
        loss = sum(F.mse_loss(critic(critic_inputs), target) for critic in self.critics)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()

        if self.update_count % self.policy_delay == 0:
            self.critics.requires_grad_(False)
            predicted_actions = self.actor_action(self.actor, states) / self.action_limit
            actor_inputs = torch.cat((states, predicted_actions), dim=-1)
            actor_loss = -self.critics[0](actor_inputs).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            self.critics.requires_grad_(True)
            with torch.no_grad():
                for target_model, model in ((self.actor_target, self.actor), (self.critics_target, self.critics)):
                    for target_parameter, parameter in zip(target_model.parameters(), model.parameters()):
                        target_parameter.lerp_(parameter, self.target_rate)
        return float(loss.detach())
