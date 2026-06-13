import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import DQN, OpponentAwareDQN


class Agent:
    def __init__(
        self,
        state_size,
        action_size,
        lr=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        replay_buffer_size=10000,
        batch_size=64,
        agent_arch="mlp",
        history_window=20,
        summary_feature_count=9,
        opponent_class_count=0,
        aux_opponent_loss_weight=0.0,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.agent_arch = agent_arch
        self.history_window = history_window
        self.summary_feature_count = summary_feature_count
        self.opponent_class_count = opponent_class_count
        self.aux_opponent_loss_weight = aux_opponent_loss_weight

        self.replay_buffer = deque(maxlen=replay_buffer_size)

        self.q_network = self._build_network()
        self.target_network = self._build_network()
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.opponent_criterion = nn.CrossEntropyLoss()

    def _build_network(self):
        if self.agent_arch == "mlp":
            return DQN(self.state_size, self.action_size)
        if self.agent_arch == "opponent_gru":
            return OpponentAwareDQN(
                action_size=self.action_size,
                history_window=self.history_window,
                summary_feature_count=self.summary_feature_count,
                opponent_class_count=self.opponent_class_count,
            )
        raise ValueError(f"Unknown agent_arch '{self.agent_arch}'")

    def policy_outputs(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values, opponent_logits = self.q_network.forward_with_aux(state_tensor)
        logits = None if opponent_logits is None else opponent_logits.squeeze(0).cpu().numpy()
        return q_values.squeeze(0).cpu().numpy(), logits

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        q_values, _ = self.policy_outputs(state)
        return int(np.argmax(q_values))

    def store_transition(self, state, action, reward, next_state, done, opponent_id=-1):
        self.replay_buffer.append((state, action, reward, next_state, done, opponent_id))

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones, opponent_ids = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        opponent_ids = torch.LongTensor(opponent_ids)

        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q_values = next_q_values.max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * max_next_q_values

        current_q_values, opponent_logits = self.q_network.forward_with_aux(states)
        current_q_values = current_q_values.gather(1, actions).squeeze()
        q_loss = self.criterion(current_q_values, target_q_values)
        total_loss = q_loss

        aux_loss_value = 0.0
        opponent_accuracy = None
        if opponent_logits is not None and self.aux_opponent_loss_weight > 0:
            valid_mask = opponent_ids >= 0
            if torch.any(valid_mask):
                valid_logits = opponent_logits[valid_mask]
                valid_targets = opponent_ids[valid_mask]
                aux_loss = self.opponent_criterion(valid_logits, valid_targets)
                total_loss = total_loss + self.aux_opponent_loss_weight * aux_loss
                aux_loss_value = float(aux_loss.item())
                predictions = valid_logits.argmax(dim=1)
                opponent_accuracy = float((predictions == valid_targets).float().mean().item())

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            "q_loss": float(q_loss.item()),
            "aux_loss": aux_loss_value,
            "total_loss": float(total_loss.item()),
            "opponent_accuracy": opponent_accuracy,
        }

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
