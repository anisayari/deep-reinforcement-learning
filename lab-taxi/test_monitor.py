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

    def test_seed_replays_actions_without_changing_the_global_generator(self):
        import numpy as np
        from agent import Agent

        env = Mock(spec=["reset", "step"])
        env.reset.return_value = (1, {})
        env.step.return_value = (2, 1, True, False, {})
        previous = np.random.get_state()
        self.addCleanup(np.random.set_state, previous)
        np.random.seed(981)
        expected = np.random.RandomState(981).random_sample()
        interact(env, Agent(), 25, 5, seed=3, verbose=False)
        actions = [args[0][0] for args in env.step.call_args_list]
        self.assertEqual(np.random.random_sample(), expected)
        env.step.reset_mock()
        interact(env, Agent(), 25, 5, seed=3, verbose=False)
        self.assertEqual([args[0][0] for args in env.step.call_args_list], actions)
        self.assertEqual(actions, np.random.RandomState(3).choice(6, size=25).tolist())

    def test_legacy_tuple_observation_remains_intact(self):
        env, agent = Mock(), Mock()
        env.reset.return_value = (3, 5)
        env.step.return_value = ((4, 5), -1, True, {})
        interact(env, agent, 1, 1, verbose=False)
        agent.select_action.assert_called_once_with((3, 5))

    def test_nonfinite_rewards_do_not_reach_learning_or_the_score(self):
        for reward in [float("nan"), float("inf"), float("-inf")]:
            env, agent = Mock(), Mock()
            env.reset.return_value = 1
            env.step.return_value = (2, reward, True, {})
            with self.assertRaises(ValueError):
                interact(env, agent, 1, 1, verbose=False)
            agent.step.assert_not_called()

    def test_invalid_seed_and_sizes_fail_before_reset(self):
        env = Mock()
        for options in ({"seed": -1}, {"seed": 2**32}, {"window": 2.5}, {"num_episodes": True}):
            with self.assertRaises(ValueError):
                interact(env, Mock(), **options, verbose=False)
        env.reset.assert_not_called()
