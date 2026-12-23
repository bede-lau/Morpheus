import json
import sys
import unittest

from pipeline.training.skill_search import maximize


class SkillSearchTest(unittest.TestCase):
    def test_improves_poor_initial_on_a_deterministic_objective(self):
        def evaluate(params):
            return -((params["reach"] - .73) ** 2 + (params["tilt"] + .45) ** 2)

        best, history = maximize(evaluate, {"reach": (0., 1.), "tilt": (-1., 1.)},
                                 initial={"reach": 0., "tilt": 1.}, seed=7, budget=96)
        self.assertLess(abs(best["reach"] - .73), .08)
        self.assertLess(abs(best["tilt"] + .45), .08)
        self.assertEqual(best, max(history, key=lambda row: row["score"])["params"])
        self.assertGreater(evaluate(best), history[0]["score"])

    def test_seeded_and_independent_of_bounds_order(self):
        def evaluate(params):
            return params["b"] - params["a"]

        bounds = {"b": (-1, 1), "a": (0, 10)}
        first = maximize(evaluate, bounds, seed=23)
        self.assertEqual(first, maximize(evaluate, {"a": (0, 10), "b": (-1, 1)}, seed=23))
        self.assertNotEqual(first[1], maximize(evaluate, bounds, seed=24)[1])
        self.assertEqual(len(first[1]), 24)

    def test_clips_initial_and_preserves_fixed_and_missing_parameters(self):
        initial = {"reach": 5, "tilt": -6, "height": -20}
        bounds = {"reach": (0, 1), "tilt": (-1, 1), "height": (2, 2), "speed": (0, 6)}
        best, history = maximize(lambda _: 0, bounds, initial=initial, budget=9)
        expected = {"reach": 1., "tilt": -1., "height": 2., "speed": 3.}
        self.assertEqual(history[0], {"params": expected, "score": 0.})
        self.assertEqual(best, expected)
        self.assertEqual(initial, {"reach": 5, "tilt": -6, "height": -20})
        for row in history:
            for name, (lo, hi) in bounds.items():
                self.assertLessEqual(lo, row["params"][name])
                self.assertLessEqual(row["params"][name], hi)

    def test_exact_budget_and_json_history_in_evaluation_order(self):
        for budget in (0, 1, 7, 24):
            with self.subTest(budget=budget):
                calls = []

                def evaluate(params):
                    calls.append(params.copy())
                    params.clear()
                    return -len(calls)

                best, history = maximize(evaluate, {"x": (0, 4)}, budget=budget)
                self.assertEqual(len(calls), budget)
                self.assertEqual(history, [{"params": p, "score": -i} for i, p in enumerate(calls, 1)])
                self.assertEqual(json.loads(json.dumps(history, allow_nan=False)), history)
                self.assertEqual(best, calls[0] if calls else None)
                if best is not None:
                    best.clear()
                    self.assertEqual(history[0]["params"], calls[0])

    def test_cancellation_returns_incumbent_and_completed_history(self):
        for cancel_after in (0, 3, 9):
            with self.subTest(cancel_after=cancel_after):
                decisions = iter([None] * cancel_after + [False])
                bounds = {"x": (0, 1)}

                def evaluate(params):
                    return params["x"]

                _, full_history = maximize(evaluate, bounds, budget=24)
                best, history = maximize(evaluate, bounds, budget=24, check=lambda: next(decisions))
                self.assertEqual(history, full_history[:cancel_after])
                self.assertEqual(best, max(history, key=lambda row: row["score"])["params"] if history else None)

    def test_callback_exceptions_propagate(self):
        def abort(*_):
            raise RuntimeError("aborted")

        with self.assertRaisesRegex(RuntimeError, "aborted"):
            maximize(lambda _: self.fail("evaluated after check raised"), {"x": (0, 1)}, check=abort)
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            maximize(abort, {"x": (0, 1)})

    def test_rejects_invalid_inputs_before_evaluating(self):
        for bounds in ([], {3: (0, 1)}, {"x": 1}, {"x": (0, 1, 2)},
                       {"x": (2, 1)}, {"x": (0, float("nan"))}, {"x": (-float("inf"), 1)},
                       {"x": ("0", 1)}):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                maximize(lambda _: self.fail("invalid bounds evaluated"), bounds)
        for budget in (-1, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                maximize(lambda _: self.fail("invalid budget evaluated"), {"x": (0, 1)}, budget=budget)
        for initial in ([], {"unknown": 0}, {"x": float("inf")}):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                maximize(lambda _: self.fail("invalid initial evaluated"), {"x": (0, 1)}, initial=initial)

    def test_rejects_nonfinite_or_nonnumeric_scores(self):
        for score in (float("nan"), float("inf"), float("-inf"), 1j, "2", None):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "evaluation score"):
                maximize(lambda _: score, {"x": (0, 1)})

    def test_extreme_finite_bounds_produce_json_safe_values(self):
        limit = sys.float_info.max
        best, history = maximize(lambda _: 0, {"x": (-limit, limit)}, initial={"x": limit})
        self.assertEqual(best, {"x": limit})
        self.assertTrue(all(-limit <= row["params"]["x"] <= limit for row in history))
        json.dumps(history, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
