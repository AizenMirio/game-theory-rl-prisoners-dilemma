"""Repeated Prisoner's Dilemma environment and hand-coded opponents."""

import random
from typing import Callable, Dict, Tuple

import numpy as np


SUMMARY_FEATURE_COUNT = 9
STRATEGY_SUMMARY_FEATURE_COUNT = 15
PAYOFF_MATRIX = {
    (0, 0): (3, 3),
    (0, 1): (0, 5),
    (1, 0): (5, 0),
    (1, 1): (1, 1),
}


class PrisonersDilemmaEnv:
    """A compact repeated Prisoner's Dilemma environment.

    Actions are encoded as:
    - 0: cooperate
    - 1: defect

    Supported state encodings:

    - `full_history`:
      padded full episode history for both agent and opponent
    - `window_summary`:
      last-k action windows for both players plus compact summary features
    - `strategy_summary`:
      small hand-crafted state built from the opponent family structure
    """

    def __init__(self, max_iterations=200, state_mode="full_history", history_window=20):
        self.max_iterations = max_iterations
        self.state_mode = state_mode
        self.history_window = history_window
        self._validate_state_config()
        self.reset()

    def _validate_state_config(self):
        valid_modes = {"full_history", "window_summary", "strategy_summary"}
        if self.state_mode not in valid_modes:
            options = ", ".join(sorted(valid_modes))
            raise ValueError(f"Unknown state_mode '{self.state_mode}'. Available: {options}")
        if self.history_window <= 0:
            raise ValueError("history_window must be positive")

    @property
    def state_size(self):
        if self.state_mode == "full_history":
            return 2 * self.max_iterations
        if self.state_mode == "window_summary":
            return 2 * self.history_window + SUMMARY_FEATURE_COUNT
        return STRATEGY_SUMMARY_FEATURE_COUNT

    def reset(self):
        self.player_score = 0
        self.computer_score = 0
        self.iterations = 0
        self.last_player_action = None
        self.last_computer_action = None
        self.history = [[], []]
        self.count = 0
        return self._get_state()

    def _get_state(self):
        if self.state_mode == "full_history":
            return self._full_history_state()
        if self.state_mode == "window_summary":
            return self._window_summary_state()
        return self._strategy_summary_state()

    def _full_history_state(self):
        agent_history = np.full(self.max_iterations, -1, dtype=np.float32)
        opponent_history = np.full(self.max_iterations, -1, dtype=np.float32)

        if self.history[0]:
            history_length = min(len(self.history[0]), self.max_iterations)
            agent_history[:history_length] = self.history[0][:history_length]
            opponent_history[:history_length] = self.history[1][:history_length]

        return np.concatenate([agent_history, opponent_history]).astype(np.float32)

    def _window_summary_state(self):
        agent_window = self._recent_window(self.history[0])
        opponent_window = self._recent_window(self.history[1])
        summary = self._summary_features()
        return np.concatenate([agent_window, opponent_window, summary]).astype(np.float32)

    def _strategy_summary_state(self):
        rounds_played = len(self.history[0])
        progress = rounds_played / self.max_iterations
        next_round_parity = float(rounds_played % 2)

        last_agent = self._nth_last(self.history[0], 1)
        second_last_agent = self._nth_last(self.history[0], 2)
        last_opponent = self._nth_last(self.history[1], 1)
        second_last_opponent = self._nth_last(self.history[1], 2)

        has_agent_defected = float(np.any(np.array(self.history[0], dtype=np.float32) == 1)) if self.history[0] else 0.0
        has_opponent_defected = (
            float(np.any(np.array(self.history[1], dtype=np.float32) == 1)) if self.history[1] else 0.0
        )
        opponent_cooperate_rate = (
            float(np.mean(np.array(self.history[1], dtype=np.float32) == 0)) if self.history[1] else 0.0
        )

        consistency = self._strategy_consistency_flags()

        return np.array(
            [
                progress,
                next_round_parity,
                last_agent,
                second_last_agent,
                last_opponent,
                second_last_opponent,
                has_agent_defected,
                has_opponent_defected,
                opponent_cooperate_rate,
                *consistency,
            ],
            dtype=np.float32,
        )

    def _recent_window(self, history):
        window = np.full(self.history_window, -1, dtype=np.float32)
        if history:
            recent = history[-self.history_window :]
            window[-len(recent) :] = recent
        return window

    def _summary_features(self):
        rounds_played = len(self.history[0])
        if rounds_played == 0:
            return np.zeros(SUMMARY_FEATURE_COUNT, dtype=np.float32)

        agent_history = np.array(self.history[0], dtype=np.float32)
        opponent_history = np.array(self.history[1], dtype=np.float32)
        mutual_cooperate = np.logical_and(agent_history == 0, opponent_history == 0).mean()
        mutual_defect = np.logical_and(agent_history == 1, opponent_history == 1).mean()

        return np.array(
            [
                rounds_played / self.max_iterations,
                np.mean(agent_history == 0),
                np.mean(opponent_history == 0),
                mutual_cooperate,
                mutual_defect,
                float(np.any(agent_history == 1)),
                float(np.any(opponent_history == 1)),
                self._defection_streak(self.history[0]) / self.history_window,
                self._defection_streak(self.history[1]) / self.history_window,
            ],
            dtype=np.float32,
        )

    def _defection_streak(self, history):
        streak = 0
        for action in reversed(history):
            if action == 1:
                streak += 1
            else:
                break
        return min(streak, self.history_window)

    def _nth_last(self, history, n):
        if len(history) < n:
            return -1.0
        return float(history[-n])

    def _strategy_consistency_flags(self):
        if not self.history[1]:
            return np.ones(6, dtype=np.float32)

        return np.array(
            [
                float(self._matches_always_cooperate()),
                float(self._matches_always_defect()),
                float(self._matches_tit_for_tat()),
                float(self._matches_grudger()),
                float(self._matches_forgiving_tit_for_tat()),
                float(self._matches_alternate()),
            ],
            dtype=np.float32,
        )

    def _matches_always_cooperate(self):
        return all(action == 0 for action in self.history[1])

    def _matches_always_defect(self):
        return all(action == 1 for action in self.history[1])

    def _matches_tit_for_tat(self):
        if self.history[1][0] != 0:
            return False
        for idx in range(1, len(self.history[1])):
            if self.history[1][idx] != self.history[0][idx - 1]:
                return False
        return True

    def _matches_grudger(self):
        for idx, opponent_action in enumerate(self.history[1]):
            expected = 1 if any(action == 1 for action in self.history[0][:idx]) else 0
            if opponent_action != expected:
                return False
        return True

    def _matches_forgiving_tit_for_tat(self):
        for idx, opponent_action in enumerate(self.history[1]):
            if idx < 2:
                expected = 0
            else:
                expected = 1 if self.history[0][idx - 1] == 1 and self.history[0][idx - 2] == 1 else 0
            if opponent_action != expected:
                return False
        return True

    def _matches_alternate(self):
        for idx, opponent_action in enumerate(self.history[1]):
            expected = idx % 2
            if opponent_action != expected:
                return False
        return True

    # Computer strategies
    def random_strategy(self):
        return random.choice([0, 1])

    def always_cooperate(self):
        return 0

    def always_defect(self):
        return 1

    def tit_for_tat(self):
        if len(self.history[0]) > 0:
            return self.history[0][-1]
        return 0

    def grudger(self):
        if any(action == 1 for action in self.history[0]):
            return 1
        return 0

    def forgiving_tit_for_tat(self):
        """Defect only after two consecutive agent defections."""
        if len(self.history[0]) >= 2 and self.history[0][-1] == 1 and self.history[0][-2] == 1:
            return 1
        return 0

    def alternate(self):
        self.count += 1
        if self.count % 2 == 0:
            return 1
        return 0

    def strategy_registry(self) -> Dict[str, Callable[[], int]]:
        return {
            "random": self.random_strategy,
            "always_cooperate": self.always_cooperate,
            "always_defect": self.always_defect,
            "tit_for_tat": self.tit_for_tat,
            "grudger": self.grudger,
            "forgiving_tit_for_tat": self.forgiving_tit_for_tat,
            "alternate": self.alternate,
        }

    def choose_strategy(self):
        return self.get_strategy(self.choose_strategy_name())

    def choose_strategy_name(self) -> str:
        return random.choice(list(self.strategy_registry().keys()))

    def get_strategy(self, name: str) -> Callable[[], int]:
        strategies = self.strategy_registry()
        if name not in strategies:
            available = ", ".join(sorted(strategies))
            raise ValueError(f"Unknown strategy '{name}'. Available: {available}")
        return strategies[name]

    def step(self, player_action: int, computer_strategy: Callable[[], int]) -> Tuple[np.ndarray, float, bool, int, int]:
        computer_action = computer_strategy()
        self.last_player_action = player_action
        self.last_computer_action = computer_action

        self.history[0].append(player_action)
        self.history[1].append(computer_action)

        # These are immediate per-round payoffs. Training/evaluation code accumulates them over the episode.
        player_payoff, computer_payoff = PAYOFF_MATRIX[(player_action, computer_action)]
        self.player_score = player_payoff
        self.computer_score = computer_payoff
        self.iterations += 1

        state = self._get_state()
        reward = player_payoff
        done = self.iterations >= self.max_iterations
        return state, reward, done, self.player_score, self.computer_score
