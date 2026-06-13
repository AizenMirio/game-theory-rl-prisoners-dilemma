import unittest

import numpy as np

from agent import Agent
from model import OpponentAwareDQN


class TestOpponentAwareModel(unittest.TestCase):
    def test_opponent_aware_dqn_output_shapes(self):
        model = OpponentAwareDQN(
            action_size=2,
            history_window=4,
            summary_feature_count=9,
            opponent_class_count=7,
        )
        batch = np.zeros((3, 17), dtype=np.float32)
        q_values, logits = model.forward_with_aux(__import__("torch").FloatTensor(batch))
        self.assertEqual(tuple(q_values.shape), (3, 2))
        self.assertEqual(tuple(logits.shape), (3, 7))

    def test_agent_train_returns_aux_metrics_for_opponent_gru(self):
        agent = Agent(
            state_size=17,
            action_size=2,
            batch_size=4,
            agent_arch="opponent_gru",
            history_window=4,
            summary_feature_count=9,
            opponent_class_count=7,
            aux_opponent_loss_weight=0.2,
        )
        state = np.zeros(17, dtype=np.float32)
        for _ in range(4):
            agent.store_transition(state, 0, 1.0, state, False, opponent_id=2)
        stats = agent.train()
        self.assertIsNotNone(stats)
        self.assertIn("q_loss", stats)
        self.assertIn("aux_loss", stats)
        self.assertIn("total_loss", stats)
        self.assertIn("opponent_accuracy", stats)


if __name__ == "__main__":
    unittest.main()
