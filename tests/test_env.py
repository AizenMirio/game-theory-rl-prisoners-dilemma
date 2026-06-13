import unittest

import numpy as np

from env import PAYOFF_MATRIX, PrisonersDilemmaEnv


class TestPrisonersDilemmaEnv(unittest.TestCase):
    def test_full_history_state_shape_and_padding(self):
        env = PrisonersDilemmaEnv(max_iterations=5, state_mode="full_history")
        state = env.reset()

        self.assertEqual(state.shape, (10,))
        np.testing.assert_array_equal(state, np.full(10, -1, dtype=np.float32))

        state, _, _, _, _ = env.step(1, lambda: 0)
        expected = np.array([1, -1, -1, -1, -1, 0, -1, -1, -1, -1], dtype=np.float32)
        np.testing.assert_array_equal(state, expected)

    def test_window_summary_state_shape_and_features(self):
        env = PrisonersDilemmaEnv(max_iterations=5, state_mode="window_summary", history_window=3)
        state = env.reset()

        self.assertEqual(state.shape, (15,))
        np.testing.assert_array_equal(
            state,
            np.array([-1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        )

        state, _, _, _, _ = env.step(1, lambda: 0)
        self.assertEqual(state.shape, (15,))
        np.testing.assert_array_equal(state[:3], np.array([-1, -1, 1], dtype=np.float32))
        np.testing.assert_array_equal(state[3:6], np.array([-1, -1, 0], dtype=np.float32))
        np.testing.assert_allclose(
            state[6:],
            np.array(
                [
                    0.2,  # progress
                    0.0,  # agent cooperate rate
                    1.0,  # opponent cooperate rate
                    0.0,  # mutual cooperation rate
                    0.0,  # mutual defection rate
                    1.0,  # agent defected yet
                    0.0,  # opponent defected yet
                    1 / 3,  # agent defection streak / history_window
                    0.0,  # opponent defection streak / history_window
                ],
                dtype=np.float32,
            ),
            atol=1e-6,
        )

    def test_strategy_summary_state_shape_and_consistency_flags(self):
        env = PrisonersDilemmaEnv(max_iterations=5, state_mode="strategy_summary", history_window=3)
        state = env.reset()

        self.assertEqual(state.shape, (15,))
        np.testing.assert_array_equal(
            state,
            np.array(
                [
                    0.0,  # progress
                    0.0,  # next round parity
                    -1.0,
                    -1.0,
                    -1.0,
                    -1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,  # always cooperate consistent
                    1.0,  # always defect consistent
                    1.0,  # tit for tat consistent
                    1.0,  # grudger consistent
                    1.0,  # forgiving tit for tat consistent
                    1.0,  # alternate consistent
                ],
                dtype=np.float32,
            ),
        )

        state, _, _, _, _ = env.step(1, env.grudger)
        np.testing.assert_allclose(
            state,
            np.array(
                [
                    0.2,  # progress
                    1.0,  # next round parity
                    1.0,
                    -1.0,
                    0.0,
                    -1.0,
                    1.0,
                    0.0,
                    1.0,
                    1.0,  # always cooperate still consistent
                    0.0,  # always defect no longer consistent
                    1.0,  # tit for tat still consistent after first round
                    1.0,  # grudger still consistent
                    1.0,  # forgiving tit for tat still consistent
                    1.0,  # alternate still consistent after first round
                ],
                dtype=np.float32,
            ),
            atol=1e-6,
        )

    def test_payoff_matrix(self):
        for (agent_action, opponent_action), expected in PAYOFF_MATRIX.items():
            env = PrisonersDilemmaEnv(max_iterations=1)
            _, reward, done, player_payoff, opponent_payoff = env.step(
                agent_action, lambda action=opponent_action: action
            )
            self.assertEqual((player_payoff, opponent_payoff), expected)
            self.assertEqual(reward, expected[0])
            self.assertTrue(done)

    def test_tit_for_tat_copies_previous_agent_action(self):
        env = PrisonersDilemmaEnv(max_iterations=3)
        _, _, _, _, opponent_payoff = env.step(1, env.tit_for_tat)
        self.assertEqual(env.last_computer_action, 0)
        self.assertEqual(opponent_payoff, 0)

        env.step(0, env.tit_for_tat)
        self.assertEqual(env.last_computer_action, 1)

    def test_grudger_defects_forever_after_one_agent_defection(self):
        env = PrisonersDilemmaEnv(max_iterations=4)
        env.step(0, env.grudger)
        self.assertEqual(env.last_computer_action, 0)

        env.step(1, env.grudger)
        self.assertEqual(env.last_computer_action, 0)

        env.step(0, env.grudger)
        self.assertEqual(env.last_computer_action, 1)

    def test_forgiving_tit_for_tat_requires_two_consecutive_defections(self):
        env = PrisonersDilemmaEnv(max_iterations=5)
        env.step(1, env.forgiving_tit_for_tat)
        self.assertEqual(env.last_computer_action, 0)

        env.step(0, env.forgiving_tit_for_tat)
        self.assertEqual(env.last_computer_action, 0)

        env.reset()
        env.step(1, env.forgiving_tit_for_tat)
        env.step(1, env.forgiving_tit_for_tat)
        env.step(0, env.forgiving_tit_for_tat)
        self.assertEqual(env.last_computer_action, 1)

    def test_alternate_switches_each_round(self):
        env = PrisonersDilemmaEnv(max_iterations=4)
        env.step(0, env.alternate)
        self.assertEqual(env.last_computer_action, 0)
        env.step(0, env.alternate)
        self.assertEqual(env.last_computer_action, 1)
        env.step(0, env.alternate)
        self.assertEqual(env.last_computer_action, 0)


if __name__ == "__main__":
    unittest.main()
