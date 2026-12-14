# These tests verify that the contextual Thompson-sampling policy behaves as
# expected for action selection, reward updates, persistence, and validation.

import json
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from contextual_bandit import (
    BanditAction,
    NUDGE_TYPES,
    SANDWICH_GOALS,
    ContextualCombinatorialThompsonSampling,
    participant_state_directory,
)
from participant_state import load_participant_state, save_session_profile, save_session_summary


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

    def test_candidates_exclude_participants_current_choice(self):
        policy = ContextualCombinatorialThompsonSampling()

        candidates = policy._candidates(
            {"previous_choice": "Egg & Watercress"}
        )

        self.assertTrue(candidates)
        self.assertTrue(
            all(action.sandwich_goal != "Egg & Watercress" for action in candidates)
        )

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

    def test_posterior_interval_does_not_change_future_sampling(self):
        monitored = ContextualCombinatorialThompsonSampling(random_seed=14)
        unmonitored = ContextualCombinatorialThompsonSampling(random_seed=14)
        context = {"attempt": 1, "previous_choice": "BLT"}
        action = BanditAction("Warning", "Chicken & Bacon")

        monitored.posterior_reward_interval(context, action)

        monitored_decision = monitored.select(context)
        unmonitored_decision = unmonitored.select(context)

        self.assertEqual(monitored_decision.action, unmonitored_decision.action)
        self.assertEqual(
            monitored_decision.sampled_reward,
            unmonitored_decision.sampled_reward,
        )

    def test_posterior_interval_matches_samples_after_observation(self):
        policy = ContextualCombinatorialThompsonSampling(
            nudge_types=("Test",),
            sandwich_goals=("Goal",),
            sandwich_ranking=("Goal",),
            random_seed=22,
        )
        context = {"attempt": 1}
        decision = policy.select(context)
        policy.observe(decision, rank_change=0)

        mean, lower, upper = policy.posterior_reward_interval(
            context,
            decision.action,
        )
        sampled_parameters = policy._sample_parameters(15000)
        sampled_rewards = policy._features(context, decision.action) @ sampled_parameters
        sampled_lower, sampled_upper = np.quantile(sampled_rewards, (0.025, 0.975))

        self.assertAlmostEqual(mean, float(np.mean(sampled_rewards)), delta=0.1)
        self.assertAlmostEqual(lower, float(sampled_lower), delta=0.15)
        self.assertAlmostEqual(upper, float(sampled_upper), delta=0.15)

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

    def test_previous_choice_is_not_encoded_in_context(self):
        policy = ContextualCombinatorialThompsonSampling()

        no_previous_choice = policy._context_features({"attempt": 1})
        previous_blt = policy._context_features(
            {"attempt": 1, "previous_choice": "BLT"}
        )

        self.assertTrue(np.array_equal(no_previous_choice, previous_blt))

    def test_initial_choice_is_encoded_in_context(self):
        policy = ContextualCombinatorialThompsonSampling()

        no_initial_choice = policy._context_features({"attempt": 1})
        initial_blt = policy._context_features(
            {"attempt": 1, "initial_choice": "BLT"}
        )

        self.assertFalse(np.array_equal(no_initial_choice, initial_blt))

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

    def test_participants_share_one_bandit_but_keep_separate_contexts(self):
        with tempfile.TemporaryDirectory() as directory:
            participants_dir = Path(directory) / "participant_states"
            first = load_participant_state(
                SimpleNamespace(identity="room-a"),
                {"experimental_id": "P001", "previous_choice": "BLT"},
                participants_dir,
            )
            second = load_participant_state(
                SimpleNamespace(identity="room-b"),
                {"experimental_id": "P002", "previous_choice": "Prawn Mayo"},
                participants_dir,
            )

            self.assertIs(first.policy, second.policy)
            self.assertNotEqual(first.state_dir, second.state_dir)
            self.assertEqual(first.context["previous_choice"], "BLT")
            self.assertEqual(second.context["previous_choice"], "Prawn Mayo")

            decision = first.policy.select(
                {"attempt": 1, "previous_choice": first.context["previous_choice"]}
            )
            first.policy.observe(decision, rank_change=1)

            self.assertEqual(second.policy.observation_count, 1)

    def test_participant_session_count_defaults_and_advances_when_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            participants_dir = Path(directory) / "participant_states"
            participant = SimpleNamespace(identity="room-a")
            state = load_participant_state(
                participant,
                {"experimental_id": "P001"},
                participants_dir,
            )

            self.assertEqual(state.context["session_count"], 0)
            summary = {
                "starting_context": dict(state.context),
                "next_session_context": {
                    "previous_choice": "BLT",
                    "previous_rank_change": 1,
                    "most_recent_improvement_target": "BLT",
                    "most_recent_improvement_nudge": "Warning",
                    "participant_name": "Ada",
                    "hobby": "pottery",
                    "weekend_plans": "visit a gallery",
                },
            }
            summary_path = Path(directory) / "summary.json"
            latest_context_path = save_session_summary(
                state,
                "2026-12-11_13-00-00_000000",
                summary,
                summary_path,
            )
            self.assertFalse((state.state_dir / "contexts").exists())
            latest_context = json.loads(
                latest_context_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(latest_context),
                {"session_timestamp", "next_session_context"},
            )
            self.assertEqual(
                latest_context["next_session_context"],
                summary["next_session_context"],
            )

            restored = load_participant_state(
                participant,
                {"experimental_id": "P001"},
                participants_dir,
            )
            self.assertEqual(restored.context["session_count"], 1)
            self.assertEqual(
                summary["next_session_context"]["session_count"],
                1,
            )
            saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved_summary["next_session_context"]["session_count"],
                1,
            )
            self.assertEqual(
                saved_summary["next_session_context"]["participant_name"],
                "Ada",
            )
            self.assertEqual(
                saved_summary["next_session_context"]["hobby"],
                "pottery",
            )
            self.assertEqual(
                saved_summary["next_session_context"]["weekend_plans"],
                "visit a gallery",
            )

    def test_invalid_participant_session_count_defaults_to_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            participants_dir = Path(directory) / "participant_states"
            state = load_participant_state(
                SimpleNamespace(identity="room-a"),
                {"experimental_id": "P001", "session_count": True},
                participants_dir,
            )

            self.assertEqual(state.context["session_count"], 0)

    def test_participant_profile_is_normalized_and_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            participants_dir = Path(directory) / "participant_states"
            state = load_participant_state(
                SimpleNamespace(identity="room-a"),
                {
                    "experimental_id": "P001",
                    "participant_name": "  Ada  ",
                    "hobby": "  pottery  ",
                    "weekend_plans": "  visit a gallery  ",
                },
                participants_dir,
            )

            self.assertEqual(state.context["participant_name"], "Ada")
            self.assertEqual(state.context["hobby"], "pottery")
            self.assertEqual(state.context["weekend_plans"], "visit a gallery")

    def test_transcript_profile_updates_saved_context_without_changing_count(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            participant = SimpleNamespace(identity="P001")
            state = load_participant_state(participant, {}, base / "participants")
            summary_path = base / "summary.json"
            summary = {
                "starting_context": dict(state.context),
                "next_session_context": dict(state.context),
            }
            latest_context_path = save_session_summary(
                state, "first", summary, summary_path
            )
            profile = {
                "participant_name": "Alex",
                "hobby": "walking",
                "weekend_plans": "No plans",
            }
            save_session_profile(
                state, "first", summary_path, latest_context_path, profile
            )

            restored = load_participant_state(participant, {}, base / "participants")
            self.assertEqual(restored.context["session_count"], 1)
            for field, value in profile.items():
                self.assertEqual(restored.context[field], value)
                self.assertEqual(
                    json.loads(summary_path.read_text())["next_session_context"][field],
                    value,
                )

    def test_late_profile_does_not_replace_newer_session_context(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            participant = SimpleNamespace(identity="P001")
            participants_dir = base / "participants"
            first = load_participant_state(participant, {}, participants_dir)
            first_summary = base / "first.json"
            first_latest_context = save_session_summary(
                first, "first",
                {"starting_context": dict(first.context),
                 "next_session_context": dict(first.context)},
                first_summary,
            )
            second = load_participant_state(participant, {}, participants_dir)
            save_session_summary(
                second, "second",
                {"starting_context": dict(second.context),
                 "next_session_context": dict(second.context)},
                base / "second.json",
            )
            save_session_profile(
                first, "first", first_summary, first_latest_context,
                {"participant_name": "Alex", "hobby": None, "weekend_plans": None},
            )
            restored = load_participant_state(participant, {}, participants_dir)
            self.assertEqual(restored.context["session_count"], 2)
            self.assertIsNone(restored.context["participant_name"])
