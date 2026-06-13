import torch
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def _encode(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

    def forward(self, x):
        features = self._encode(x)
        return self.fc3(features)

    def forward_with_aux(self, x):
        return self.forward(x), None


class OpponentAwareDQN(nn.Module):
    """DQN with an explicit history encoder and opponent-classification head.

    The model expects the flat `window_summary` state layout:

    [recent_agent_actions, recent_opponent_actions, compact_summary_features]
    """

    def __init__(
        self,
        action_size,
        history_window,
        summary_feature_count,
        opponent_class_count,
        history_hidden_size=32,
        summary_hidden_size=32,
        trunk_hidden_size=64,
    ):
        super().__init__()
        self.history_window = history_window
        self.summary_feature_count = summary_feature_count
        self.opponent_class_count = opponent_class_count

        self.history_gru = nn.GRU(input_size=4, hidden_size=history_hidden_size, batch_first=True)
        self.summary_proj = nn.Linear(summary_feature_count, summary_hidden_size)
        self.fc1 = nn.Linear(history_hidden_size + summary_hidden_size, trunk_hidden_size)
        self.fc2 = nn.Linear(trunk_hidden_size, trunk_hidden_size)
        self.q_head = nn.Linear(trunk_hidden_size, action_size)
        self.opponent_head = nn.Linear(trunk_hidden_size, opponent_class_count)

    def _split_state(self, x):
        agent_history = x[:, : self.history_window]
        opponent_history = x[:, self.history_window : 2 * self.history_window]
        summary = x[:, 2 * self.history_window :]
        return agent_history, opponent_history, summary

    def _encode_history(self, agent_history, opponent_history):
        valid_mask = ((agent_history >= 0) & (opponent_history >= 0)).float()
        normalized_positions = (
            torch.arange(self.history_window, device=agent_history.device, dtype=agent_history.dtype).unsqueeze(0) + 1.0
        ) / float(self.history_window)
        normalized_positions = normalized_positions.expand(agent_history.size(0), -1)

        sequence = torch.stack(
            [
                torch.clamp(agent_history, min=0.0),
                torch.clamp(opponent_history, min=0.0),
                valid_mask,
                normalized_positions,
            ],
            dim=-1,
        )
        _, hidden = self.history_gru(sequence)
        return hidden[-1]

    def _encode(self, x):
        agent_history, opponent_history, summary = self._split_state(x)
        history_features = self._encode_history(agent_history, opponent_history)
        summary_features = F.relu(self.summary_proj(summary))
        features = torch.cat([history_features, summary_features], dim=1)
        features = F.relu(self.fc1(features))
        features = F.relu(self.fc2(features))
        return features

    def forward(self, x):
        features = self._encode(x)
        return self.q_head(features)

    def forward_with_aux(self, x):
        features = self._encode(x)
        return self.q_head(features), self.opponent_head(features)
