# These tests verify that the contextual Thompson-sampling policy behaves as
# expected for action selection, reward updates, persistence, and validation.

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contextual_bandit import (
    BanditAction,
    NUDGE_TYPES,
    SANDWICH_GOALS,
    ContextualCombinatorialThompsonSampling,
    participant_state_directory,
)


class ContextualCombinatorialThompsonSamplingTests(unittest.TestCase):
    # The tests below verify action selection, reward updates, and persistence.

    def test_positive_rank_change_increases_posterior_mean_reward(self):
        policy = ContextualCombinatorialThompsonSampling(
            random_seed=2,
        )
        decision = policy.select({})
        prior_reward = policy.posterior_mean_reward(
            decision.context,
            decision.action,
        )

        policy.observe(decision, rank_change=1)
        posterior_reward = policy.posterior_mean_reward(
            decision.context,
            decision.action,
        )

        self.assertGreater(posterior_reward, prior_reward)
        self.assertEqual(policy.observation_count, 1)

    def test_rank_change_uses_configured_sandwich_order(self):
        policy = ContextualCombinatorialThompsonSampling()
        self.assertEqual(policy.rank_change("Chicken & Bacon", "BLT"), 2)
        self.assertEqual(policy.rank_change("Chicken & Bacon", "Chicken & Bacon"), 0)
        self.assertEqual(policy.rank_change("Chicken & Bacon", "Prawn Mayo"), -2)
        self.assertEqual(policy.rank_change("Prawn Mayo", "BLT"), 4)

    def test_posterior_reward_interval_contains_mean(self):
        policy = ContextualCombinatorialThompsonSampling(random_seed=4)
        context = {"attempt": 1, "previous_choice": "BLT"}
        action = BanditAction("Warning", "Chicken & Bacon")

        mean, lower, upper = policy.posterior_reward_interval(
            context,
            action,
            samples=32,
        )

        self.assertLessEqual(lower, mean)
        self.assertLessEqual(mean, upper)

    def test_context_features_preserve_attempt_order(self):
        policy = ContextualCombinatorialThompsonSampling()
        first_context = {
            "attempt": 3,
            "initial_choice": "BLT",
            "attempt_history": (
                (1, "Social Influence", "Chicken & Bacon", -1, "BLT"),
                (2, "Warning", "Prawn Mayo", -2, "Prawn Mayo"),
            ),
        }
        reordered_context = {
            "attempt": 3,
            "initial_choice": "BLT",
            "attempt_history": (
                (1, "Warning", "Prawn Mayo", -2, "Prawn Mayo"),
                (2, "Social Influence", "Chicken & Bacon", -1, "BLT"),
            ),
        }

        first_features = policy._context_features(first_context)
        reordered_features = policy._context_features(reordered_context)

        self.assertEqual(len(first_features), policy._context_dimension)
        self.assertFalse(np.array_equal(first_features, reordered_features))

    def test_context_encodes_choice_after_failed_attempt(self):
        policy = ContextualCombinatorialThompsonSampling()
        retained_choice = policy._context_features(
            {
                "initial_choice": "BLT",
                "previous_choice": "BLT",
                "attempt_history": (
                    (1, "Warning", "Chicken & Bacon", 0, "BLT"),
                ),
            }
        )
        changed_choice = policy._context_features(
            {
                "initial_choice": "BLT",
                "previous_choice": "Prawn Mayo",
                "attempt_history": (
                    (1, "Warning", "Chicken & Bacon", -2, "Prawn Mayo"),
                ),
            }
        )

        self.assertFalse(np.array_equal(retained_choice, changed_choice))

    def test_previous_choice_is_encoded_in_context(self):
        policy = ContextualCombinatorialThompsonSampling()

        no_previous_choice = policy._context_features({"attempt": 1})
        previous_blt = policy._context_features(
            {"attempt": 1, "previous_choice": "BLT"}
        )

        self.assertFalse(np.array_equal(no_previous_choice, previous_blt))

    def test_previous_rank_change_and_improvement_target_are_encoded(self):
        policy = ContextualCombinatorialThompsonSampling()
        base_context = {"attempt": 1, "previous_choice": "BLT"}
        improved_context = {
            **base_context,
            "previous_rank_change": 1,
            "most_recent_improvement_target": "BLT",
        }
        worse_context = {
            **base_context,
            "previous_rank_change": -1,
        }

        base_features = policy._context_features(base_context)
        improved_features = policy._context_features(improved_context)
        worse_features = policy._context_features(worse_context)

        self.assertFalse(np.array_equal(base_features, improved_features))
        self.assertFalse(np.array_equal(improved_features, worse_features))

    def test_most_recent_improvement_target_is_encoded(self):
        policy = ContextualCombinatorialThompsonSampling()
        no_improvement = policy._context_features({"attempt": 1})
        improvement = policy._context_features(
            {"attempt": 1, "most_recent_improvement_target": "Chicken & Bacon"}
        )

        self.assertFalse(np.array_equal(no_improvement, improvement))

    def test_decision_retains_attempt_history(self):
        policy = ContextualCombinatorialThompsonSampling(random_seed=3)
        attempt_history = ((1, "Anchoring", "Chicken & Bacon", False),)

        decision = policy.select(
            {
                "attempt": 2,
                "attempt_history": attempt_history,
            }
        )

        self.assertEqual(decision.context["attempt_history"], attempt_history)

    def test_observation_persists_across_policy_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            policy = ContextualCombinatorialThompsonSampling(
                state_path=state_path,
                random_seed=5,
            )
            decision = policy.select({"previous_choice": "BLT"})
            policy.observe(decision, rank_change=1)

            restored = ContextualCombinatorialThompsonSampling(
                state_path=state_path,
            )

            self.assertEqual(restored.observation_count, 1)
            self.assertEqual(restored.nudge_types, NUDGE_TYPES)
            self.assertEqual(restored.sandwich_goals, SANDWICH_GOALS)
            self.assertEqual(
                restored.sandwich_ranking,
                (
                    "Prawn Mayo",
                    "Cheese & Red Onion",
                    "Chicken & Bacon",
                    "Egg & Watercress",
                    "BLT",
                ),
            )
            self.assertEqual(restored._events[0]["rank_change"], 1)

    def test_rejects_saved_policy_state_with_wrong_feature_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "model": "legacy-gaussian-reward",
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "model"):
                ContextualCombinatorialThompsonSampling(
                    state_path=state_path,
                )

    def test_participant_state_directory_is_stable_and_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            base_directory = Path(directory)
            first = participant_state_directory("P001", base_directory)
            second = participant_state_directory("P001", base_directory)

            self.assertEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(first.name.startswith("P001-"))

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            participant_state_directory("  ", base_directory)
