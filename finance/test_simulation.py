import random
import unittest

import numpy as np

from syntheticChrissAlmgren import MarketEnvironment


class SimulationTests(unittest.TestCase):
    def test_isolated_random_sequences(self):
        before = random.getstate()
        first, second = MarketEnvironment(4), MarketEnvironment(4)
        for _ in range(10):
            self.assertEqual(first.step(0)[-1].price, second.step(0)[-1].price)
        self.assertEqual(random.getstate(), before)

    def test_zero_risk_matches_equal_trades(self):
        env = MarketEnvironment(num_tr=10, lqd_time=10, lambd=0)
        trades = env.get_trade_list()
        np.testing.assert_allclose(trades, env.total_shares / 10)
        inventory = env.total_shares - np.cumsum(trades)
        variance = env.singleStepVariance * env.tau * np.sum(inventory**2)
        self.assertAlmostEqual(env.get_AC_variance(env.total_shares) / variance, 1)
        env.start_transactions()
        for remaining in range(10, 0, -1):
            _, reward, done, _ = env.step(1 / remaining)
            self.assertTrue(np.isfinite(reward).all())
        self.assertTrue(done)
        self.assertAlmostEqual(env.get_AC_expected_shortfall(env.total_shares),
                               env.get_expected_shortfall(env.total_shares))

    def test_default_and_small_risk(self):
        for risk in [1e-6, 1e-20, 1e-25]:
            env = MarketEnvironment(lambd=risk)
            trades = env.get_trade_list()
            self.assertAlmostEqual(trades.sum() / env.total_shares, 1)
            self.assertTrue((trades > 0).all())
            variance = env.singleStepVariance * env.tau * np.sum((env.total_shares - np.cumsum(trades)) ** 2)
            self.assertAlmostEqual(env.get_AC_variance(env.total_shares) / variance, 1)
            self.assertTrue(np.isfinite(env.compute_AC_utility(env.total_shares)))

    def test_invalid_parameters(self):
        for options in [dict(lambd=-1), dict(lqd_time=0), dict(num_tr=0), dict(num_tr=1, lqd_time=60)]:
            with self.assertRaises(ValueError):
                MarketEnvironment(**options)
