"""Small, data-free checks for the NumPy trainer and validation protocol."""

import unittest

import numpy as np
from dominance import calibrate, shortlist
from ensemble import fit, predict
from scenarios import sample


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.x = rng.normal(size=(500, 64))
        self.x[:, 11:16] = 1
        self.x[:, 17:22] = 0.2
        self.y = self.x[:, :5].argmax(axis=1)
        self.counts = np.eye(5)[self.y]

    def test_learns_and_preserves_probability_mass(self):
        model = fit(self.x, self.counts, epochs=3, rounds=6)
        scores = predict(model, self.x)
        self.assertGreater((scores.argmax(axis=1) == self.y).mean(), 0.8)
        np.testing.assert_allclose(scores.sum(axis=1), 1)
        self.x[:, 11:15] = 0
        np.testing.assert_array_equal(predict(model, self.x)[:, 4], 1)

    def test_soft_targets_shift_the_distribution(self):
        x = np.ones((120, 64))
        counts = np.tile([1, 1, 1, 1, 6], (len(x), 1))
        model = fit(x, counts, epochs=3, rounds=2)
        p = predict(model, x[:1])[0]
        self.assertEqual(p.argmax(), 4)
        self.assertGreater(p[4], 0.35)
        self.assertTrue(np.all(np.isfinite(p)))

    def test_shortlist_uses_margin_and_singletons_have_one_choice(self):
        scores = np.array([[0.4, 0.35, 0.25, 0, 0]] * 2)
        chosen = shortlist(scores, np.array([3, 1]), [0.5, 0.3, 0.1, 0, 0])
        np.testing.assert_array_equal(chosen, [[1, 0, 1, 0, 0], [1, 0, 0, 0, 0]])

    def test_calibration_excludes_structural_wins(self):
        model = fit(self.x, self.counts, epochs=1, rounds=1)
        self.x[:, 17:22] = [1, 0, 0, 0, 0]
        result = calibrate(self.x, np.full(len(self.x), "natural"), [[v] for v in self.y], model)
        self.assertEqual(result["cuts"], [0] * 5)
        self.assertEqual(result["confidence"], 0.8)

    def test_sampling_matches_population_and_strategy_constraints(self):
        rng = np.random.default_rng(17)
        for profile in ["natural", "hard", "ui", "boundary", "dove", "small"]:
            scenarios = list(sample(rng, profile, 150))
            for world in scenarios:
                self.assertEqual(sum(world["counts"]), world["population"])
                self.assertEqual(len(world["enabled"]), len(world["counts"]))
                self.assertTrue(80 <= world["days"] <= 200)
                if profile == "hard":
                    self.assertGreaterEqual(min(world["counts"]), 2)
            if profile == "natural":
                self.assertEqual(len({tuple(w["enabled"]) for w in scenarios}), 31)


if __name__ == "__main__":
    unittest.main()
