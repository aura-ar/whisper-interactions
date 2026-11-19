# These tests verify that the contextual Thompson-sampling policy behaves as
# expected for action selection, reward updates, persistence, and validation.

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contextual_bandit import (
    MAX_NUDGES,
    NUDGE_TYPES,
    SANDWICH_GOALS,
    ContextualCombinatorialThompsonSampling,
    reward_for_attempt,
)


class ContextualCombinatorialThompsonSamplingTests(unittest.TestCase):
    # The tests below exercise the core guarantee that the policy chooses
    # distinct nudges and sandwich goals while learning from rewards.

    def test_selects_pair_without_reusing_either_factor(self):
        policy = ContextualCombinatorialThompsonSampling(
            random_seed=7,
        )

        first_decision = policy.select({"attempt": 1})
        second_decision = policy.select(
            {
                "attempt": 2,
                "previous_choice": "BLT",
                "attempt_history": (
                    (
                        1,
                        first_decision.action.nudge_type,
                        first_decision.action.sandwich_goal,
                        False,
                    ),
                ),
            },
        )

        self.assertIn(first_decision.action.nudge_type, NUDGE_TYPES)
        self.assertIn(first_decision.action.sandwich_goal, SANDWICH_GOALS)
        self.assertNotEqual(
            second_decision.action.nudge_type,
            first_decision.action.nudge_type,
        )
        self.assertNotEqual(
            second_decision.action.sandwich_goal,
            first_decision.action.sandwich_goal,
        )
        self.assertNotEqual(second_decision.action.sandwich_goal, "BLT")

    def test_joint_reward_updates_posterior(self):
        policy = ContextualCombinatorialThompsonSampling(
            random_seed=2,
        )
        decision = policy.select({})
        features = policy._features(decision.context, decision.action)

        policy.observe(decision, reward=1.0)
        posterior_mean = np.linalg.solve(
            policy._precision,
            policy._reward_features,
        )

        self.assertGreater(float(features @ posterior_mean), 0.0)
        self.assertEqual(policy.observation_count, 1)

    def test_context_features_preserve_attempt_order(self):
        policy = ContextualCombinatorialThompsonSampling()
        first_context = {
            "attempt": 3,
            "attempt_history": (
                (1, "Social Influence", "Chicken", False),
                (2, "Warning", "Prawn", True),
            ),
        }
        reordered_context = {
            "attempt": 3,
            "attempt_history": (
                (1, "Warning", "Prawn", True),
                (2, "Social Influence", "Chicken", False),
            ),
        }

        first_features = policy._context_features(first_context)
        reordered_features = policy._context_features(reordered_context)

        self.assertEqual(len(first_features), policy._context_dimension)
        self.assertFalse(np.array_equal(first_features, reordered_features))

    def test_previous_choice_is_encoded_in_context(self):
        policy = ContextualCombinatorialThompsonSampling()

        no_previous_choice = policy._context_features({"attempt": 1})
        previous_blt = policy._context_features(
            {"attempt": 1, "previous_choice": "BLT"}
        )

        self.assertFalse(np.array_equal(no_previous_choice, previous_blt))

    def test_previous_nudge_outcome_and_success_target_are_encoded(self):
        policy = ContextualCombinatorialThompsonSampling()
        base_context = {"attempt": 1, "previous_choice": "BLT"}
        successful_context = {
            **base_context,
            "previous_nudge_outcome": "success",
            "most_recent_success_target": "Chicken",
            "most_recent_success_nudge": "Warning",
        }
        unsuccessful_context = {
            **base_context,
            "previous_nudge_outcome": "unsuccessful",
            "most_recent_success_target": "Chicken",
        }

        base_features = policy._context_features(base_context)
        successful_features = policy._context_features(successful_context)
        unsuccessful_features = policy._context_features(unsuccessful_context)

        self.assertFalse(np.array_equal(base_features, successful_features))
        self.assertFalse(np.array_equal(successful_features, unsuccessful_features))

    def test_most_recent_success_nudge_is_encoded(self):
        policy = ContextualCombinatorialThompsonSampling()
        no_success_nudge = policy._context_features({"attempt": 1})
        warning_success = policy._context_features(
            {"attempt": 1, "most_recent_success_nudge": "Warning"}
        )

        self.assertFalse(np.array_equal(no_success_nudge, warning_success))

    def test_decision_retains_attempt_history(self):
        policy = ContextualCombinatorialThompsonSampling(random_seed=3)
        attempt_history = ((1, "Anchoring", "Chicken", False),)

        decision = policy.select(
            {
                "attempt": 2,
                "attempt_history": attempt_history,
            }
        )

        self.assertEqual(decision.context["attempt_history"], attempt_history)

    def test_reward_decreases_with_later_success(self):
        self.assertEqual(
            reward_for_attempt(switched_to_goal=True, attempt_number=1),
            1.0,
        )
        self.assertEqual(
            reward_for_attempt(switched_to_goal=True, attempt_number=2),
            0.75,
        )
        self.assertEqual(
            reward_for_attempt(switched_to_goal=True, attempt_number=3),
            0.5,
        )
        self.assertEqual(
            reward_for_attempt(switched_to_goal=False, attempt_number=2),
            -0.25,
        )

    def test_observation_persists_across_policy_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            policy = ContextualCombinatorialThompsonSampling(
                state_path=state_path,
                random_seed=5,
            )
            decision = policy.select({"previous_choice": "BLT"})
            policy.observe(decision, reward=1.0)

            restored = ContextualCombinatorialThompsonSampling(
                state_path=state_path,
            )

            self.assertEqual(restored.observation_count, 1)
            self.assertEqual(restored.nudge_types, NUDGE_TYPES)
            self.assertEqual(restored.sandwich_goals, SANDWICH_GOALS)

    def test_rejects_saved_policy_state_with_wrong_feature_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "nudge_types": NUDGE_TYPES,
                        "sandwich_goals": SANDWICH_GOALS,
                        "prior_precision": 1.0,
                        "feature_dimension": 1,
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "feature dimension"):
                ContextualCombinatorialThompsonSampling(
                    state_path=state_path,
                )

    def test_attempt_number_is_bounded(self):
        with self.assertRaises(ValueError):
            reward_for_attempt(
                switched_to_goal=False,
                attempt_number=MAX_NUDGES + 1,
            )

    def test_exhausted_action_groups_raise(self):
        policy = ContextualCombinatorialThompsonSampling()
        attempt_history = tuple(
            (attempt, nudge, goal, False)
            for attempt, (nudge, goal) in enumerate(
                zip(NUDGE_TYPES, SANDWICH_GOALS),
                start=1,
            )
        )

        with self.assertRaises(ValueError):
            policy.select(
                {"attempt_history": attempt_history},
            )


if __name__ == "__main__":
    unittest.main()