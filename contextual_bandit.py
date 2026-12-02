from __future__ import annotations


import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


import numpy as np

# This policy learns which sandwich-nudge combinations are most effective by
# modeling the interaction between customer context, previous choices, and the
# action pair selected for the next recommendation.
# The stored state allows the policy to resume without forgetting previous
# observations between agent restarts.

# Possible nudges.  These values must stay consistent with the live agent and
# with any persisted policy state.
NUDGE_TYPES = ("Social Influence", "Warning", "Anchoring")

# Possible sandwich goals.  This tuple controls both action generation and
# one-hot context/action feature encoding.
SANDWICH_GOALS = (
    "BLT",
    "Egg & Watercress",
    "Chicken & Bacon",
    "Cheese & Red Onion",
    "Prawn Mayo",
)

# The ranking is ordered from lowest preference to highest preference.
# rank_change(new_choice) minus rank_change(previous_choice) is therefore
# positive when a participant moves toward the first position's opposite end,
# which is BLT in this list.
SANDWICH_RANKING = (
    "Prawn Mayo",
    "Cheese & Red Onion",
    "Chicken & Bacon",
    "Egg & Watercress",
    "BLT",
)

# The conversation is allowed to make at most this many nudge attempts.  It also
# determines how many fixed-size history slots are allocated in the context
# feature vector.
MAX_NUDGES = 3


@dataclass(frozen=True)
class BanditAction:
    """One complete action: a persuasion nudge plus a sandwich goal."""

    # The frozen dataclass prevents accidental mutation after an action is made.
    nudge_type: str
    sandwich_goal: str


@dataclass(frozen=True)
class BanditDecision:
    """The context and sampled action returned by one select() call."""

    # A unique ID connects an observed reward back to the decision that produced it.
    decision_id: str
    # A copy of the conversation state used to score candidates and for replay.
    context: dict[str, Any]
    # The nudge/sandwich pair chosen for this decision.
    action: BanditAction
    # The sampled reward estimate used to select this action; it is exploratory,
    # not the posterior mean or the final observed reward.
    sampled_reward: float


class ContextualCombinatorialThompsonSampling:
    """Contextual linear Thompson sampling for sandwich rank-change rewards.

    The model combines customer context with nudge and sandwich features.  It
    estimates one coefficient vector for the entire linear reward function,
    learns from observed rank changes, and uses Thompson sampling to balance
    exploration of uncertain actions with exploitation of promising actions.
    """

    def __init__(
        self,
        *,
        nudge_types: tuple[str, ...] = NUDGE_TYPES,
        sandwich_goals: tuple[str, ...] = SANDWICH_GOALS,
        sandwich_ranking: tuple[str, ...] = SANDWICH_RANKING,
        prior_precision: float = 1.0,
        reward_noise_variance: float = 1.0,
        state_path: Path | None = None,
        random_seed: int | None = None,
    ) -> None:
        # An empty action set would make candidate generation impossible.
        if not nudge_types or not sandwich_goals:
            raise ValueError("Both action groups must have at least one value")
        # The precision must be positive because it is used as a denominator and
        # determines how strongly coefficients are pulled toward the prior mean.
        if prior_precision <= 0:
            raise ValueError("prior_precision must be positive")
        # Reward variance must be positive because it represents observation noise.
        if reward_noise_variance <= 0:
            raise ValueError("reward_noise_variance must be positive")
        # The ranking must be a permutation of the action goals.  Duplicate or
        # missing names would make rank differences ambiguous.
        if len(sandwich_ranking) != len(sandwich_goals) or set(sandwich_ranking) != set(sandwich_goals):
            raise ValueError("sandwich_ranking must contain each sandwich goal exactly once")

        # Tuples make the configured sets stable and protect against later mutation.
        self.nudge_types = tuple(nudge_types)
        self.sandwich_goals = tuple(sandwich_goals)
        self.sandwich_ranking = tuple(sandwich_ranking)

        # Precompute the rank of every sandwich so rank_change() is a lookup plus
        # subtraction rather than scanning the ranking list repeatedly.
        self._sandwich_ranks = {
            sandwich: rank for rank, sandwich in enumerate(self.sandwich_ranking)
        }

        # Store model hyperparameters and their meaning in the inference formulas:
        # larger prior precision means a tighter default around zero coefficients;
        # larger reward noise variance means observed rewards are less informative.
        self.prior_precision = prior_precision
        self.reward_noise_variance = reward_noise_variance

        # _context_dimension is the number of numeric slots used to encode only
        # the customer/conversation state.  Its segments encode:
        # 1) constant intercept; 2) initial choice; 3) last successful nudge;
        # 4) attempt number; 5) previous choice; 6) fixed attempt-history slots;
        # 7) whether a previous rank change exists and its normalized value;
        # 8) the most recent successful improvement target.
        self._context_dimension = (
            1
            + len(sandwich_goals)
            + 1
            + len(nudge_types)
            + 1
            + 4
            + len(sandwich_goals)
            + 2
            + MAX_NUDGES
            * (1 + len(nudge_types) + len(sandwich_goals) + 1 + len(sandwich_goals) + 1)
            + 2
            + len(sandwich_goals)
            + 1
        )

        # The final feature vector contains the context, the context interacting
        # with nudge choice, the context interacting with sandwich goal, and the
        # context interacting with the complete nudge-goal pair.  One-hot action
        # encodings therefore allow separate and combined contextual effects.
        self.feature_dimension = self._context_dimension * (
            1 + len(nudge_types) + len(sandwich_goals) + len(nudge_types) * len(sandwich_goals)
        )

        self.state_path = state_path
        # NumPy's generator provides reproducible sampling when random_seed is set.
        self._rng = np.random.default_rng(random_seed)

        # _observations is used for posterior inference: each item contains a
        # complete feature vector and an integer rank change converted to float.
        self._observations: list[tuple[np.ndarray, float]] = []
        # _events is JSON-friendly metadata kept for persistence/debugging.
        self._events: list[dict[str, Any]] = []
        # Cache the posterior to avoid expensive recalculation until observe()
        # adds a new observation or the policy is restored.
        self._posterior_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.observation_count = 0

        # Restore prior observations only after every configuration property above
        # has been initialized; _load() immediately checks compatibility.
        if state_path is not None and state_path.exists():
            self._load()

    def select(
        self,
        context: dict[str, Any],
    ) -> BanditDecision:
        """Sample one reward model and choose the highest-scoring action pair."""

        # Generate every possible nudge/sandwich combination for this context.
        candidates = self._candidates(context)
        if not candidates:
            raise ValueError("No valid action pairs remain for the supplied context")

        # Draw one coefficient vector from the Gaussian posterior.  A separate
        # coefficient can affect each context/action combination.
        sampled_parameters = self._sample_parameters(1)[:, 0]

        # Project every candidate's features through the sampled coefficients.
        # This produces an estimate of rank-change reward under one random draw.
        action_values = [
            self._predicted_reward(context, action, sampled_parameters)
            for action in candidates
        ]

        # Argmax implements Thompson selection: each candidate is favored in
        # proportion to the probability that it is the true optimum.
        selected_index = int(np.argmax(action_values))
        action = candidates[selected_index]

        # Return an immutable action bundle plus a unique ID.  A copy of context
        # prevents callers from later mutating the context recorded by the result.
        return BanditDecision(
            decision_id=str(uuid.uuid4()),
            context=dict(context),
            action=action,
            sampled_reward=action_values[selected_index],
        )

    def observe(self, decision: BanditDecision, rank_change: int) -> None:
        """Record the rank change produced after a decision and update the model."""

        # Booleans are subclasses of int in Python, but they are not valid rewards.
        # NumPy integer subclasses are accepted as a convenience.
        if isinstance(rank_change, (bool, np.bool_)) or not isinstance(
            rank_change,
            (int, np.integer),
        ):
            raise ValueError("rank_change must be an integer")

        # The largest possible positive or negative change is one edge of the
        # ranking to the other.
        maximum_change = len(self.sandwich_ranking) - 1
        if not -maximum_change <= rank_change <= maximum_change:
            raise ValueError("rank_change is outside the configured sandwich ranking")

        # Fail rather than persist observations for action names outside the current
        # policy configuration.
        if decision.action.nudge_type not in self.nudge_types:
            raise ValueError("decision contains an unknown nudge type")
        if decision.action.sandwich_goal not in self.sandwich_goals:
            raise ValueError("decision contains an unknown sandwich goal")

        # Recreate the exact feature vector for this context/action pair.
        features = self._features(decision.context, decision.action)
        reward = float(rank_change)

        # Append a pair to the inference dataset.  These are the sufficient
        # observations needed to update the linear Gaussian posterior.
        self._observations.append((features, reward))

        # Keep a JSON-friendly event record for later saves and debugging.
        self._events.append(
            {
                "decision_id": decision.decision_id,
                "context": decision.context,
                "nudge_type": decision.action.nudge_type,
                "sandwich_goal": decision.action.sandwich_goal,
                "rank_change": rank_change,
            }
        )
        self.observation_count += 1

        # Observations changed, so cached posterior mean/factors are no longer valid.
        self._posterior_cache = None

        # If configured, immediately persist the event before returning.
        if self.state_path is not None:
            self._save()

    def rank_change(self, previous_choice: str, new_choice: str) -> int:
        """Return movement along the configured ranking after a new choice."""

        # Both names must belong to the ranking before indexes are compared.
        if previous_choice not in self._sandwich_ranks:
            raise ValueError("previous_choice is not in the sandwich ranking")
        if new_choice not in self._sandwich_ranks:
            raise ValueError("new_choice is not in the sandwich ranking")

        # Rank values increase toward BLT, so positive values move toward BLT;
        # negative values move toward Prawn Mayo; zero means no rank movement.
        return self._sandwich_ranks[new_choice] - self._sandwich_ranks[previous_choice]

    def posterior_reward_interval(
        self,
        context: dict[str, Any],
        action: BanditAction,
        *,
        samples: int = 200,
    ) -> tuple[float, float, float]:
        """Return posterior mean and central 95% interval for a candidate reward."""

        # Use at least two samples so np.quantile has a meaningful range.
        if samples < 2:
            raise ValueError("samples < 2: cannot calculate a posterior interval")

        # Draw several coefficient vectors, then apply each vector to the same
        # context/action feature vector.  The resulting array is reward uncertainty.
        parameter_samples = self._sample_parameters(samples)
        rewards = self._features(context, action) @ parameter_samples

        # Quantiles define the central 95% probability interval.
        lower, upper = np.quantile(rewards, (0.025, 0.975))
        return float(np.mean(rewards)), float(lower), float(upper)

    def posterior_mean_reward(
        self,
        context: dict[str, Any],
        action: BanditAction,
    ) -> float:
        """Return the posterior mean estimate of a candidate's rank reward."""

        # The first item in the posterior tuple is the coefficient mean.
        posterior_mean, _, _ = self._posterior()
        return self._predicted_reward(context, action, posterior_mean)

    def _candidates(self, context: dict[str, Any]) -> list[BanditAction]:
        """Create the Cartesian product of all nudges and sandwich goals."""

        # The context argument is deliberately unused because candidate availability
        # is currently the same for every conversation state.
        return [
            BanditAction(nudge_type, sandwich_goal)
            for nudge_type in self.nudge_types
            for sandwich_goal in self.sandwich_goals
        ]

    def _predicted_reward(
        self,
        context: dict[str, Any],
        action: BanditAction,
        parameters: np.ndarray,
    ) -> float:
        """Apply one coefficient vector to one context/action feature vector."""

        # Matrix multiplication sums every learned coefficient times its feature value.
        return float(self._features(context, action) @ parameters)

    def _posterior(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return posterior mean plus factors needed to sample coefficients."""

        # Return the cache immediately after observations are unchanged.
        if self._posterior_cache is not None:
            return self._posterior_cache

        # With no observations, the posterior mean is exactly the prior mean (zero)
        # and no weighted feature/cholesky factors exist yet.
        if not self._observations:
            self._posterior_cache = (
                np.zeros(self.feature_dimension, dtype=np.float64),
                np.empty((0, self.feature_dimension), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
            )
            return self._posterior_cache

        # Stack observations into X (one feature row per decision) and y (one reward
        # per row).  Each reward is the rank change observed after that decision.
        features = np.vstack([item[0] for item in self._observations])
        rewards = np.asarray([item[1] for item in self._observations], dtype=np.float64)

        # This is the dual-form Gaussian precision matrix.  It has size number of
        # observations, rather than feature dimension, and avoids an explicit inverse.
        small_precision = (
            np.eye(len(features))
            + (features @ features.T)
            / (self.prior_precision * self.reward_noise_variance)
        )

        # Cholesky factorization makes posterior sampling and posterior solves
        # numerically more stable than explicitly computing an inverse matrix.
        cholesky = np.linalg.cholesky(small_precision)

        # This is the dual-form posterior mean.  It expresses coefficients as weighted
        # sums of observations.
        posterior_mean = (
            features.T
            @ np.linalg.solve(small_precision, rewards)
            / (self.prior_precision * self.reward_noise_variance)
        )

        # Cache the mean, observation feature matrix, and factor.  features is named
        # weighted_features in sampling code because it is passed through its dual form.
        self._posterior_cache = (
            posterior_mean,
            features,
            cholesky,
        )
        return self._posterior_cache

    def _sample_parameters(self, count: int) -> np.ndarray:
        """Draw coefficient vectors from the current Gaussian posterior."""

        # Unpack the posterior mean and cached factors used for the dual-form sample.
        posterior_mean, weighted_features, cholesky = self._posterior()

        # A standard-normal prior coefficient is scaled by inverse square root precision.
        # The result has columns for independent parameter samples.
        prior_samples = self._rng.standard_normal(
            (self.feature_dimension, count)
        ) / math.sqrt(self.prior_precision)

        # If no observations exist, the posterior equals the zero-mean prior plus a
        # random draw, with posterior_mean contributing no shift.
        if not len(weighted_features):
            return posterior_mean[:, None] + prior_samples

        # Draw observation noise for each sample and subtract it from each reward in
        # the dual-form residual.  This produces posterior uncertainty and correlation.
        rewards = np.asarray([item[1] for item in self._observations])
        observation_noise = self._rng.standard_normal(
            (len(weighted_features), count)
        ) * math.sqrt(self.reward_noise_variance)
        residual = rewards[:, None] - weighted_features @ prior_samples - observation_noise

        # Solve with the Cholesky factors instead of inverting the precision matrix.
        correction = np.linalg.solve(
            cholesky.T,
            np.linalg.solve(cholesky, residual),
        )

        # Map the observation-space correction back to coefficient space.
        return prior_samples + (
            weighted_features.T @ correction
        ) / (self.prior_precision * self.reward_noise_variance)

    def _features(self, context: dict[str, Any], action: BanditAction) -> np.ndarray:
        """Build the dense numeric feature vector for a context/action pair."""

        # Encode customer/conversation state once.  It will be reused in each action
        # interaction segment below.
        context_features = self._context_features(context)

        # Allocate two one-hot vectors.  Exactly one nudge position and exactly one
        # sandwich position are set to 1.0, so the action indices are identifiable.
        nudge_features = np.zeros(len(self.nudge_types), dtype=np.float64)
        goal_features = np.zeros(len(self.sandwich_goals), dtype=np.float64)
        nudge_features[self.nudge_types.index(action.nudge_type)] = 1.0
        goal_features[self.sandwich_goals.index(action.sandwich_goal)] = 1.0

        # The outer product creates one-hot indicators for every nudge/sandwich pair.
        # Flattening turns the 2-D matrix into the pair's feature indices.
        pair_features = np.outer(nudge_features, goal_features).ravel()

        # Concatenate:
        # 1. base context features;
        # 2. context multiplied by nudge indicators;
        # 3. context multiplied by sandwich-goal indicators;
        # 4. context multiplied by nudge+sandwich pair indicators.
        # np.kron expands every one-hot or combined action indicator across the full
        # context vector, allowing context-dependent nudge and goal effects.
        return np.concatenate(
            (
                context_features,
                np.kron(nudge_features, context_features),
                np.kron(goal_features, context_features),
                np.kron(pair_features, context_features),
            )
        )

    def _context_features(self, context: dict[str, Any]) -> np.ndarray:
        """Encode the current conversation state into a fixed-length vector."""

        # All values are NumPy floats in [approximately -1, 1] or simple 0/1 flags.
        # The fixed dimension lets observations with missing history be compared safely.
        features = np.zeros(self._context_dimension, dtype=np.float64)
        index = 0

        # Segment 1: constant intercept.  It gives the model an always-on baseline term.
        features[index] = 1.0
        index += 1

        # Segment 2: initial choice.  Position 0 means unknown/no initial choice;
        # positions 1 onward correspond to the configured sandwich list.
        initial_choice = context.get("initial_choice")
        initial_choice_index = (
            self.sandwich_goals.index(initial_choice) + 1
            if initial_choice in self.sandwich_goals
            else 0
        )
        features[index + initial_choice_index] = 1.0
        index += len(self.sandwich_goals) + 1

        # Segment 3: nudge used for the last successful rank improvement, if known.
        most_recent_improvement_nudge = context.get("most_recent_improvement_nudge")
        improvement_nudge_index = (
            self.nudge_types.index(most_recent_improvement_nudge) + 1
            if most_recent_improvement_nudge in self.nudge_types
            else 0
        )
        features[index + improvement_nudge_index] = 1.0
        index += len(self.nudge_types) + 1

        # Segment 4: attempt number.  Attempts 1, 2, 3 have dedicated positions;
        # all later/unknown attempts share the final overflow position.
        attempt = context.get("attempt")
        attempt_index = attempt - 1 if attempt in (1, 2, 3) else 3
        features[index + attempt_index] = 1.0
        index += 4

        # Segment 5: previous/current choice.  Unknown names get one dedicated
        # "known-name but outside the list" position; None gets the unknown position.
        previous_choice = context.get("previous_choice")
        previous_index = (
            self.sandwich_goals.index(previous_choice) + 1
            if previous_choice in self.sandwich_goals
            else 0 if previous_choice is None else len(self.sandwich_goals) + 1
        )
        features[index + previous_index] = 1.0
        index += len(self.sandwich_goals) + 2

        # Segment 6: fixed attempt-history slots.  Every slot always has the same size,
        # even when the conversation has fewer attempts, making the feature dimension
        # stable and preserving chronological order.
        attempt_history = context.get("attempt_history", ())
        history_slot_dimension = (
            1
            + len(self.nudge_types)
            + len(self.sandwich_goals)
            + 1
            + len(self.sandwich_goals)
            + 1
        )
        for history_index in range(MAX_NUDGES):
            # Missing slots are skipped structurally: they do not shift later slots.
            if history_index >= len(attempt_history):
                index += history_slot_dimension
                continue

            # Each history entry is (attempt, nudge, sandwich goal, rank change,
            # choice after attempt).  The first four fields are unpacked below.
            history_entry = attempt_history[history_index]
            _, nudge_type, sandwich_goal, rank_change = history_entry[:4]
            choice_after_attempt = history_entry[4] if len(history_entry) > 4 else None

            # A 1 in this slot means that this chronological attempt is present.
            features[index] = 1.0
            index += 1

            # Encode the nudge used in this attempt as a one-hot vector.
            if nudge_type in self.nudge_types:
                features[index + self.nudge_types.index(nudge_type)] = 1.0
            index += len(self.nudge_types)

            # Encode the sandwich goal selected for that nudge attempt.
            if sandwich_goal in self.sandwich_goals:
                features[index + self.sandwich_goals.index(sandwich_goal)] = 1.0
            index += len(self.sandwich_goals)

            # Normalize rank change by the largest possible rank difference so values
            # remain in a comparable scale around [-1, 1].
            maximum_change = max(1, len(self.sandwich_ranking) - 1)
            features[index] = rank_change / maximum_change
            index += 1

            # Encode the participant's resulting choice.  Position 0 represents
            # unknown/absent; positions 1 onward represent configured sandwiches.
            choice_index = (
                self.sandwich_goals.index(choice_after_attempt) + 1
                if choice_after_attempt in self.sandwich_goals
                else 0
            )
            features[index + choice_index] = 1.0
            index += len(self.sandwich_goals) + 1

        # Segment 7: the previous rank-change status and normalized value.  The flag
        # distinguishes "no result" from a real zero change (the participant stayed).
        previous_rank_change = context.get("previous_rank_change")
        features[index] = float(previous_rank_change is not None)
        index += 1
        if previous_rank_change is not None:
            maximum_change = max(1, len(self.sandwich_ranking) - 1)
            features[index] = previous_rank_change / maximum_change
        index += 1

        # Segment 8: the sandwich goal associated with the most recent positive
        # rank change, if there was an improvement.  Position 0 means none/unknown.
        most_recent_improvement_target = context.get("most_recent_improvement_target")
        improvement_target_index = (
            self.sandwich_goals.index(most_recent_improvement_target) + 1
            if most_recent_improvement_target in self.sandwich_goals
            else 0
        )
        features[index + improvement_target_index] = 1.0

        # Every required position has now been filled or intentionally left zero.
        return features

    def _save(self) -> None:
        """Atomically persist configuration and observed decisions to JSON."""

        # This method is called only when state_path was configured.
        assert self.state_path is not None

        # Creating the parent directory prevents the first save in a new deployment
        # or test directory from failing.
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

        # Payload metadata identifies the model and verifies that restored tuples,
        # hyperparameters, and feature dimensions have not changed since saving.
        payload = {
            "model": "gaussian-linear-rank-difference-v1",
            "nudge_types": self.nudge_types,
            "sandwich_goals": self.sandwich_goals,
            "sandwich_ranking": self.sandwich_ranking,
            "prior_precision": self.prior_precision,
            "reward_noise_variance": self.reward_noise_variance,
            "feature_dimension": self.feature_dimension,
            "observations": self._events,
        }

        # Write to a temporary file, then replace the destination.  Replacing the
        # complete file avoids exposing a half-written JSON document to a reader.
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.state_path.parent,
                delete=False,
            ) as file:
                json.dump(payload, file)
                temporary_path = file.name

            # os.replace is atomic on the same filesystem and is the final commit.
            os.replace(temporary_path, self.state_path)
        finally:
            # If writing or replacement failed, remove the leftover temporary file.
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def _load(self) -> None:
        """Read JSON state and rebuild numerical observations for the posterior."""

        assert self.state_path is not None

        # JSON opening is UTF-8 explicit for predictable text decoding.
        with self.state_path.open(encoding="utf-8") as file:
            payload = json.load(file)

        # The model identifier prevents an old or unrelated state format from being
        # silently interpreted with incompatible formulas.
        if payload.get("model") != "gaussian-linear-rank-difference-v1":
            raise ValueError("Saved CCB state uses an incompatible model")

        # Every structural setting must exactly match so restored feature vectors
        # occupy the same indexes and observation rewards keep the same meaning.
        if tuple(payload["nudge_types"]) != self.nudge_types:
            raise ValueError("Saved CCB state uses a different nudge action set")
        if tuple(payload["sandwich_goals"]) != self.sandwich_goals:
            raise ValueError("Saved CCB state uses a different sandwich action set")
        if tuple(payload["sandwich_ranking"]) != self.sandwich_ranking:
            raise ValueError("Saved CCB state uses a different sandwich ranking")
        if payload["prior_precision"] != self.prior_precision:
            raise ValueError("Saved CCB state uses a different prior precision")
        if payload["reward_noise_variance"] != self.reward_noise_variance:
            raise ValueError("Saved CCB state uses a different reward noise variance")
        if payload["feature_dimension"] != self.feature_dimension:
            raise ValueError("Saved CCB state has an invalid feature dimension")

        # Iterate over every saved event.  Each event is reconstructed into the same
        # feature/reward representation that would have been created by observe().
        for event in payload["observations"]:
            # Recreate the immutable action object from serialized nudge and goal names.
            action = BanditAction(
                event["nudge_type"],
                event["sandwich_goal"],
            )
            reward = event["rank_change"]

            # Recheck action names and reward bounds independently of the constructor,
            # because JSON can contain corrupted or manually edited values.
            if action.nudge_type not in self.nudge_types:
                raise ValueError("Saved CCB state contains an unknown nudge type")
            if action.sandwich_goal not in self.sandwich_goals:
                raise ValueError("Saved CCB state contains an unknown sandwich goal")
            maximum_change = len(self.sandwich_ranking) - 1
            if (
                isinstance(reward, bool)
                or not isinstance(reward, int)
                or not -maximum_change <= reward <= maximum_change
            ):
                raise ValueError("Saved CCB state contains an invalid rank change")

            # Rebuild the feature vector from the saved context and action.  Its position
            # in the observation list preserves the original chronological learning order.
            context = event["context"]
            features = self._features(context, action)
            self._observations.append((features, float(reward)))

            # Preserve the original event dictionaries for later re-saving unchanged.
            self._events.append(event)

        # Public count should match the reconstructed numerical observation count.
        self.observation_count = len(self._observations)


def participant_state_directory(
    experimental_id: str | int,
    base_directory: Path,
) -> Path:
    """Return a stable, filesystem-safe directory for one participant."""

    identifier = str(experimental_id).strip()
    if not identifier:
        raise ValueError("experimental_id must not be empty")

    safe_identifier = re.sub(r"[^A-Za-z0-9_-]+", "_", identifier).strip("_")
    if not safe_identifier:
        safe_identifier = "participant"

    identifier_hash = hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8]
    directory = base_directory / f"{safe_identifier}-{identifier_hash}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory