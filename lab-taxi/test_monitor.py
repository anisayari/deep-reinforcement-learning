import unittest
from unittest.mock import Mock

from monitor import interact


class MonitorTest(unittest.TestCase):
    def test_modern_api_time_limit_and_custom_window(self):
        env, agent = Mock(spec=["reset", "step"]), Mock()
        env.reset.return_value = (2, {})
        env.step.side_effect = [(3, 5, False, False, {}), (4, 1, False, True, {}),
                                (2, 20, True, False, {}), (1, -8, True, False, {})]
        agent.select_action.return_value = 1
        values, best = interact(env, agent, 3, 2, seed=7, verbose=False)
        self.assertEqual(list(values), [13, 6])
        self.assertEqual(best, 13)
        env.reset.assert_any_call(seed=7)
        agent.step.assert_any_call(2, 1, 5, 3, False)
        agent.step.assert_any_call(3, 1, 1, 4, True)

    def test_legacy_and_full_window_early_stop(self):
        env, agent = Mock(), Mock()
        env.reset.return_value = 9
        env.step.return_value = (1, 10, True, {})
        values, best = interact(env, agent, 105, seed=7, verbose=False)
        env.seed.assert_called_once_with(7)
        self.assertEqual((list(values), best, env.step.call_count), ([10], 10, 100))

    def test_incomplete_windows(self):
        env = Mock()
        env.reset.return_value = 0
        env.step.return_value = (1, 0, True, {})
        values, best = interact(env, Mock(), 2, 3, verbose=False)
        self.assertFalse(values)
        self.assertEqual(best, float("-inf"))
        with self.assertRaises(ValueError):
            interact(env, Mock(), 3, 0, verbose=False)
